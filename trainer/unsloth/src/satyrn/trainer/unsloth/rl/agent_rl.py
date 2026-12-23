"""Multi-turn agentic GRPO rollouts and rewards over AgentTask workspaces."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from datasets import Dataset

from satyrn.trainer.unsloth.eval.agent_eval.agent_task import AgentTask
from satyrn.trainer.unsloth.eval.agent_eval.inspect_task import (
    LOOP_REPEATS,
    LOOPED,
    STOPPED,
    TEXT_TOOL_CALL,
    TEXT_TOOL_CALL_END,
    TURN_CAP,
    agent_tools,
    grade,
    system_prompt,
    turn_signature,
)
from satyrn.trainer.unsloth.eval.agent_eval.workspace import Workspace
from satyrn.trainer.unsloth.eval.tool_calls import parse_tool_calls
from satyrn.trainer.unsloth.rl.code_tester import strip_thinking

if TYPE_CHECKING:
    from trl import GRPOTrainer

RolloutFunc = Callable[[list[list[dict]], "GRPOTrainer"], dict[str, Any]]


def prepare_agent_rl_dataset(rows: list[dict]) -> tuple[Dataset, list[AgentTask]]:
    """Build a conversational GRPO dataset and its AgentTask list from JSONL rows."""
    tasks = [AgentTask.from_manifest(row["manifest"], row["files"]) for row in rows]
    if len({task.contract for task in tasks}) != len(tasks):
        raise ValueError("Agent RL tasks must have unique contracts")
    dataset_rows = [{"prompt": [{"role": "user", "content": task.contract}], "task_name": task.name} for task in tasks]
    return Dataset.from_list(dataset_rows), tasks


def append_tokens(
    state: dict[str, Any],
    token_ids: list[int],
    mask_value: int,
    logprobs: list[float] | None,
) -> None:
    """Append generated or environment tokens, their mask value, and optional logprobs."""
    state["completion_ids"].extend(token_ids)
    state["current_ids"].extend(token_ids)
    state["env_mask"].extend([mask_value] * len(token_ids))
    if logprobs is not None:
        state["logprobs"].extend(logprobs)


def step_rollout(
    state: dict[str, Any],
    turn_ids: list[int],
    turn_logprobs: list[float] | None,
    tools: list,
    trainer: GRPOTrainer,
    max_completion_length: int,
    loop_repeats: int,
) -> None:
    """Advance one rollout by a single assistant turn and any resulting tool call outputs."""
    tokenizer = trainer.processing_class
    state["turns"] += 1
    remaining = max_completion_length - len(state["completion_ids"])
    truncated = len(turn_ids) > remaining
    if truncated:
        turn_ids = turn_ids[:remaining]
        turn_logprobs = turn_logprobs[:remaining] if turn_logprobs is not None else None
    append_tokens(state, turn_ids, 1, turn_logprobs)
    if truncated:
        state["active"] = False
        return

    decode_ids = turn_ids[:-1] if turn_ids and turn_ids[-1] == tokenizer.eos_token_id else turn_ids
    visible = strip_thinking(tokenizer.decode(decode_ids, skip_special_tokens=False))
    answer_text, tool_calls = parse_tool_calls(visible, tools)
    if not tool_calls:
        state["ending"] = TEXT_TOOL_CALL_END if TEXT_TOOL_CALL.search(answer_text) else STOPPED
        state["active"] = False
        return

    signature = turn_signature(tool_calls)
    state["repeats"] = state["repeats"] + 1 if signature == state["last_signature"] else 1
    state["last_signature"] = signature
    if state["repeats"] >= loop_repeats:
        state["ending"] = LOOPED
        state["active"] = False
        return

    tool_messages = []
    for call in tool_calls:
        if call.parse_error:
            result = state["workspace"].reject(call.function, call.parse_error)
        else:
            result, _failed = state["workspace"].call(call.function, call.arguments)
        tool_messages.append({"role": "tool", "tool_call_id": call.id, "name": call.function, "content": result})

    suffix_ids = trainer._get_tool_suffix_ids(tool_messages)
    if len(state["completion_ids"]) + len(suffix_ids) >= max_completion_length:
        state["active"] = False
        return
    suffix_logprobs = [0.0] * len(suffix_ids) if turn_logprobs is not None else None
    append_tokens(state, suffix_ids, 0, suffix_logprobs)


def summarize_rollout(state: dict[str, Any]) -> dict[str, Any]:
    """Grade one rollout workspace and return the summary dict passed to reward_agent_run."""
    workspace: Workspace = state["workspace"]
    task: AgentTask = state["task"]
    text_call = int(state["ending"] == TEXT_TOOL_CALL_END)
    return {
        "task_name": task.name,
        "turns": state["turns"],
        "ending": state["ending"],
        "self_stop": state["ending"] == STOPPED,
        "calls": workspace.calls + text_call,
        "max_calls": task.max_calls,
        "invalid_tool_calls": workspace.invalid + text_call,
        "workspace_escapes": workspace.escapes,
        "expected": list(task.expected),
        "passed": sorted(grade(workspace, task)),
        "protected_changed": sorted(task.changed_protected_paths(workspace.root)),
    }


def build_agent_rollout(
    tasks: list[AgentTask],
    max_turns: int,
    enable_thinking: bool,
    loop_repeats: int = LOOP_REPEATS,
) -> RolloutFunc:
    """Build a GRPOTrainer rollout_func running multi-turn tool calls in isolated workspaces."""
    tasks_by_contract = {task.contract: task for task in tasks}
    tools_by_name = {task.name: agent_tools(task.tools) for task in tasks}

    def rollout_func(prompts: list[list[dict]], trainer: GRPOTrainer) -> dict[str, Any]:
        tokenizer = trainer.processing_class
        max_completion_length = trainer.max_completion_length

        with ExitStack() as stack:
            states: list[dict[str, Any]] = []
            for prompt in prompts:
                task = tasks_by_contract[prompt[-1]["content"]]
                runs_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="satyrn-agent-rl-")))
                workspace = Workspace.create(task, runs_dir)
                initial_messages = [
                    {"role": "system", "content": system_prompt(task.system_prompt, workspace.root)},
                    {"role": "user", "content": task.contract},
                ]
                prompt_ids = list(
                    tokenizer.apply_chat_template(
                        initial_messages,
                        tools=task.tools,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=False,
                        enable_thinking=enable_thinking,
                    )
                )
                states.append(
                    {
                        "task": task,
                        "workspace": workspace,
                        "prompt_ids": prompt_ids,
                        "current_ids": list(prompt_ids),
                        "completion_ids": [],
                        "logprobs": [],
                        "env_mask": [],
                        "turns": 0,
                        "ending": TURN_CAP,
                        "last_signature": None,
                        "repeats": 0,
                        "active": True,
                    }
                )

            for _turn in range(1, max_turns + 1):
                active = [state for state in states if state["active"]]
                if not active:
                    break
                turn_ids_batch, turn_logprobs_batch = trainer._generate_single_turn(
                    [state["current_ids"] for state in active], None, {}, num_generations=1
                )
                for index, state in enumerate(active):
                    turn_logprobs = list(turn_logprobs_batch[index]) if turn_logprobs_batch is not None else None
                    step_rollout(
                        state,
                        list(turn_ids_batch[index]),
                        turn_logprobs,
                        tools_by_name[state["task"].name],
                        trainer,
                        max_completion_length,
                        loop_repeats,
                    )

            agent_runs = [summarize_rollout(state) for state in states]

        logprobs = [state["logprobs"] for state in states] if any(state["logprobs"] for state in states) else None
        return {
            "prompt_ids": [state["prompt_ids"] for state in states],
            "completion_ids": [state["completion_ids"] for state in states],
            "logprobs": logprobs,
            "env_mask": [state["env_mask"] for state in states],
            "agent_run": agent_runs,
        }

    return rollout_func


def score_agent_run(run: dict[str, Any]) -> float:
    """Return a reward in [0.0, 1.0] from hidden pytest results and harness rules."""
    if run["protected_changed"] or run["workspace_escapes"]:
        return 0.0
    if run["max_calls"] is not None and run["calls"] > run["max_calls"]:
        return 0.0
    expected = run["expected"]
    test_score = len(run["passed"]) / len(expected) if expected else 1.0
    if test_score == 0.0:
        return 0.0
    score = test_score if run["self_stop"] else test_score * 0.5
    score -= 0.1 * run["invalid_tool_calls"]
    return max(0.0, min(1.0, score))


def reward_agent_run(completions: list, agent_run: list[dict[str, Any]], **kwargs: object) -> list[float]:
    """Return each agent rollout's reward for GRPOTrainer."""
    return [score_agent_run(run) for run in agent_run]
