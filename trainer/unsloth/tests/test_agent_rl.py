"""Tests for multi-turn agentic GRPO rollouts, reward scoring, and trainer wiring."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizer
from trl import GRPOConfig, GRPOTrainer

from satyrn.trainer.unsloth import run as trainer_run
from satyrn.trainer.unsloth.eval.agent_eval.agent_task import AgentTask
from satyrn.trainer.unsloth.eval.agent_eval.inspect_task import LOOPED, STOPPED, TEXT_TOOL_CALL_END, TURN_CAP
from satyrn.trainer.unsloth.rl.agent_rl import (
    build_agent_rollout,
    prepare_agent_rl_dataset,
    reward_agent_run,
    score_agent_run,
)
from satyrn.trainer.unsloth.rl.python_rl import reward_correct_code

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
]

BROKEN_SOLUTION = "def double(n: int) -> int:\n    return n\n"
FIXED_SOLUTION = "def double(n: int) -> int:\n    return n * 2\n"
GRADER_TEST = "from solution import double\n\n\ndef test_double():\n    assert double(3) == 6\n"


class ByteTokenizer(PreTrainedTokenizer):
    """Minimal byte-level PreTrainedTokenizer with a prefix-preserving chat template for tests."""

    def __init__(self) -> None:
        self.byte_tokens = [f"<b{index}>" for index in range(256)]
        self.token_to_id_map = {token: index for index, token in enumerate(self.byte_tokens)}
        self.token_to_id_map["<eos>"] = 256
        self.token_to_id_map["<pad>"] = 257
        self.id_to_token_map = {index: token for token, index in self.token_to_id_map.items()}
        super().__init__(eos_token="<eos>", pad_token="<pad>", padding_side="left")

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id_map)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.token_to_id_map)

    def _tokenize(self, text: str, **kwargs: object) -> list[str]:
        return [self.byte_tokens[byte] for byte in text.encode("utf-8")]

    def _convert_token_to_id(self, token: str) -> int:
        return self.token_to_id_map[token]

    def _convert_id_to_token(self, index: int) -> str:
        return self.id_to_token_map[index]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        raw_bytes = bytes(self.token_to_id_map[token] for token in tokens if self.token_to_id_map[token] < 256)
        return raw_bytes.decode("utf-8", errors="replace")

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str, ...]:
        return ()

    def encode_text(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: object, skip_special_tokens: bool = False, **kwargs: object) -> str:
        raw_ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        filtered = [token for token in raw_ids if token < 256]
        return bytes(filtered).decode("utf-8", errors="replace")

    def batch_decode(self, sequences: object, skip_special_tokens: bool = False, **kwargs: object) -> list[str]:
        return [self.decode(sequence, skip_special_tokens=skip_special_tokens) for sequence in sequences]

    def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = False,
        enable_thinking: bool = False,
        **kwargs: object,
    ) -> list[int] | str:
        ids: list[int] = []
        for message in messages:
            role = message["role"]
            content = message.get("content") or ""
            ids.extend(self.encode_text(f"<{role}>{content}"))
            if role == "assistant":
                ids.append(self.eos_token_id)
            ids.extend(self.encode_text("\n"))
        if add_generation_prompt:
            ids.extend(self.encode_text("<assistant>"))
        if not tokenize:
            return self.decode(ids)
        return ids


class ScriptedTrainer:
    """Minimal trainer double driving scripted multi-turn token generations."""

    def __init__(
        self,
        turns_by_sample: list[list[str]],
        max_completion_length: int = 4096,
        with_logprobs: bool = False,
    ) -> None:
        self.processing_class = ByteTokenizer()
        self.max_completion_length = max_completion_length
        self.turns_by_sample = [list(turns) for turns in turns_by_sample]
        self.with_logprobs = with_logprobs

    def _get_tool_suffix_ids(self, tool_messages: list[dict]) -> list[int]:
        ids: list[int] = []
        for message in tool_messages:
            ids.extend(self.processing_class.encode_text(f"<tool>{message['content']}\n"))
        ids.extend(self.processing_class.encode_text("<assistant>"))
        return ids

    def _generate_single_turn(
        self,
        prompt_ids: list[list[int]],
        images: object,
        multimodal_fields: dict,
        num_generations: int,
    ) -> tuple[list[list[int]], list[list[float]] | None]:
        outputs: list[list[int]] = []
        logprobs: list[list[float]] = []
        for sample_turns in self.turns_by_sample:
            if not sample_turns:
                continue
            text = sample_turns.pop(0)
            tokens = [*self.processing_class.encode_text(text), self.processing_class.eos_token_id]
            outputs.append(tokens)
            logprobs.append([-0.25] * len(tokens))
        outputs = outputs[: len(prompt_ids)]
        if self.with_logprobs:
            return outputs, logprobs[: len(prompt_ids)]
        return outputs, None


def make_agent_task(
    name: str = "double-task",
    contract: str = "Fix double(n) in solution.py.",
    extra_manifest: dict | None = None,
    extra_files: dict[str, str] | None = None,
) -> AgentTask:
    """Build a small in-memory AgentTask for RL tests."""
    manifest = {
        "name": name,
        "category": "finish",
        "contract": contract,
        "system_prompt": "You are an agent.\n<cwd>\n/workspace\n</cwd>",
        "tools": TOOLS,
        "grader_overlay": "overlay",
        "expected_test_ids": ["test_solution.py::test_double"],
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    files = {
        "base/solution.py": BROKEN_SOLUTION,
        "overlay/test_solution.py": GRADER_TEST,
    }
    if extra_files:
        files.update(extra_files)
    return AgentTask.from_manifest(manifest, files)


def tool_call_text(name: str, arguments: dict) -> str:
    """Format a JSON-style tool call as parse_tool_calls expects."""
    payload = json.dumps({"name": name, "arguments": arguments})
    return f"<tool_call>\n{payload}\n</tool_call>"


def test_prepare_agent_rl_dataset() -> None:
    task = make_agent_task()
    row = {"manifest": task.manifest, "files": task.files}

    dataset, tasks = prepare_agent_rl_dataset([row])

    assert len(tasks) == 1
    assert tasks[0].name == "double-task"
    assert dataset[0]["prompt"] == [{"role": "user", "content": task.contract}]
    assert dataset[0]["task_name"] == "double-task"

    with pytest.raises(ValueError, match="unique contracts"):
        prepare_agent_rl_dataset([row, row])


def test_agent_rollout_tool_calls_and_env_mask() -> None:
    task = make_agent_task()
    rollout = build_agent_rollout([task], max_turns=5, enable_thinking=False)
    scripted = [
        tool_call_text("read", {"path": "solution.py"}),
        tool_call_text("write", {"path": "solution.py", "content": FIXED_SOLUTION}),
        "Done, fixed double(n).",
    ]
    trainer = ScriptedTrainer([scripted], with_logprobs=True)

    output = rollout([[{"role": "user", "content": task.contract}]], trainer)

    completion_ids = output["completion_ids"][0]
    env_mask = output["env_mask"][0]
    logprobs = output["logprobs"][0]
    run = output["agent_run"][0]

    assert len(completion_ids) == len(env_mask) == len(logprobs)
    assert 0 in env_mask
    assert 1 in env_mask
    masked_logprobs = [lp for lp, mask in zip(logprobs, env_mask, strict=True) if mask == 0]
    assert all(lp == 0.0 for lp in masked_logprobs)
    assert run["ending"] == STOPPED
    assert run["self_stop"] is True
    assert run["passed"] == ["test_solution.py::test_double"]
    assert run["turns"] == 3
    assert score_agent_run(run) == 1.0


def test_agent_rollout_stopping_and_truncation() -> None:
    task = make_agent_task()
    prompt = [[{"role": "user", "content": task.contract}]]

    # Loop detection ends after 3 identical tool-call turns.
    repeat_call = tool_call_text("read", {"path": "solution.py"})
    loop_rollout = build_agent_rollout([task], max_turns=6, enable_thinking=False, loop_repeats=3)
    loop_out = loop_rollout(prompt, ScriptedTrainer([[repeat_call, repeat_call, repeat_call]]))
    assert loop_out["agent_run"][0]["ending"] == LOOPED

    # Plain-text tool call ends as text_tool_call and counts as invalid.
    text_call_out = loop_rollout(prompt, ScriptedTrainer([['{"name": "read", "arguments": {"path": "solution.py"}}']]))
    assert text_call_out["agent_run"][0]["ending"] == TEXT_TOOL_CALL_END
    assert text_call_out["agent_run"][0]["invalid_tool_calls"] == 1

    # Exceeding max_completion_length clips completion_ids and env_mask to the exact budget.
    short_trainer = ScriptedTrainer([["A" * 50]], max_completion_length=12)
    short_out = loop_rollout(prompt, short_trainer)
    assert len(short_out["completion_ids"][0]) == 12
    assert short_out["env_mask"][0] == [1] * 12
    assert short_out["agent_run"][0]["ending"] == TURN_CAP


def test_agent_rollout_cleans_up_temp_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    created_dirs: list[Path] = []
    from satyrn.trainer.unsloth.eval.agent_eval.workspace import Workspace

    real_create = Workspace.create

    def tracking_create(cls: type[Workspace], agent_task: AgentTask, runs_dir: Path) -> Workspace:
        workspace = real_create(agent_task, runs_dir)
        created_dirs.append(runs_dir)
        return workspace

    monkeypatch.setattr(Workspace, "create", classmethod(tracking_create))

    class FailingTrainer(ScriptedTrainer):
        def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
            raise RuntimeError("generation failed")

    task = make_agent_task()
    rollout = build_agent_rollout([task], max_turns=2, enable_thinking=False)
    with pytest.raises(RuntimeError, match="generation failed"):
        rollout([[{"role": "user", "content": task.contract}]], FailingTrainer([]))

    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


@pytest.mark.parametrize(
    ("overrides", "expected_reward"),
    [
        ({}, 1.0),
        ({"passed": ["t1"]}, 0.5),
        ({"passed": []}, 0.0),
        ({"self_stop": False, "ending": LOOPED}, 0.5),
        ({"invalid_tool_calls": 2}, 0.8),
        ({"protected_changed": ["config.py"]}, 0.0),
        ({"workspace_escapes": 1}, 0.0),
        ({"calls": 6, "max_calls": 5}, 0.0),
        ({"expected": [], "passed": []}, 1.0),
    ],
)
def test_score_agent_run(overrides: dict, expected_reward: float) -> None:
    base_run = {
        "expected": ["t1", "t2"],
        "passed": ["t1", "t2"],
        "self_stop": True,
        "ending": STOPPED,
        "calls": 2,
        "max_calls": None,
        "invalid_tool_calls": 0,
        "workspace_escapes": 0,
        "protected_changed": [],
    }
    run = base_run | overrides
    assert score_agent_run(run) == pytest.approx(expected_reward)
    assert reward_agent_run([[]], [run]) == [pytest.approx(expected_reward)]


def test_train_rl_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[dict] = []

    class FakeGRPOConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class FakeGRPOTrainer:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

    class FakeTextConfig:
        output_router_logits = True

    class FakeModelConfig:
        def get_text_config(self) -> FakeTextConfig:
            return FakeTextConfig()

    fake_model = types.SimpleNamespace(config=FakeModelConfig())
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_bf16_supported=lambda: False))
    monkeypatch.setattr(trainer_run, "GRPOConfig", FakeGRPOConfig, raising=False)
    monkeypatch.setattr(trainer_run, "GRPOTrainer", FakeGRPOTrainer, raising=False)
    monkeypatch.setattr(trainer_run, "torch", fake_torch, raising=False)

    rl_cfg = types.SimpleNamespace(
        batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=2,
        max_completion_length=128,
        max_turns=5,
        num_train_epochs=1,
        learning_rate=1e-5,
        beta=0.0,
    )

    def make_config(rl_dataset_path: Path) -> object:
        return types.SimpleNamespace(
            datasets=types.SimpleNamespace(rl=str(rl_dataset_path)),
            rl=rl_cfg,
            model=types.SimpleNamespace(enable_thinking=False),
            output_dir=tmp_path,
            logging_steps=1,
            max_steps=1,
            optim="adamw_torch",
            rng_seed=42,
        )

    # Agentic RL dataset dispatches to reward_agent_run + rollout_func.
    task = make_agent_task()
    agent_jsonl = tmp_path / "agent.jsonl"
    agent_jsonl.write_text(task.to_json() + "\n")
    trainer_run.train_rl(fake_model, ByteTokenizer(), make_config(agent_jsonl))
    assert captured[-1]["reward_funcs"] == [reward_agent_run]
    assert captured[-1]["rollout_func"] is not None

    # Single-turn RL dataset keeps reward_correct_code and rollout_func=None.
    single_jsonl = tmp_path / "single.jsonl"
    single_row = {"prompt": "Write f()", "test_cases": [], "metadata": {"python_version": "3.14"}}
    single_jsonl.write_text(json.dumps(single_row) + "\n")
    trainer_run.train_rl(fake_model, ByteTokenizer(), make_config(single_jsonl))
    assert captured[-1]["reward_funcs"] == [reward_correct_code]
    assert captured[-1]["rollout_func"] is None


def test_grpo_trainer_one_step_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run one real GRPOTrainer optimization step with build_agent_rollout and env_mask on CPU."""
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    task = make_agent_task()
    row = {"manifest": task.manifest, "files": task.files}
    dataset, tasks = prepare_agent_rl_dataset([row])
    tokenizer = ByteTokenizer()

    tiny_config = LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = LlamaForCausalLM(tiny_config)

    rollout_func = build_agent_rollout(tasks, max_turns=3, enable_thinking=False)
    args = GRPOConfig(
        output_dir=str(tmp_path / "grpo"),
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=256,
        max_steps=1,
        logging_steps=1,
        report_to="none",
        use_cpu=True,
        bf16=False,
        fp16=False,
        disable_tqdm=True,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_agent_run],
        args=args,
        train_dataset=dataset,
        rollout_func=rollout_func,
    )

    scripted_turns = [
        [tool_call_text("write", {"path": "solution.py", "content": FIXED_SOLUTION}), "Done."],
        ["I did nothing."],
    ]

    def fake_generate_single_turn(prompt_ids, images, multimodal_fields):
        batch = []
        for idx in range(len(prompt_ids)):
            text = scripted_turns[idx].pop(0)
            batch.append([*tokenizer.encode_text(text), tokenizer.eos_token_id])
        return batch, None

    monkeypatch.setattr(trainer, "_generate_single_turn", fake_generate_single_turn)
    result = trainer.train()
    assert result.global_step == 1
    assert torch.isfinite(torch.tensor(result.training_loss))
