"""GRPO stage dataset, reward, and rollout selection."""

from __future__ import annotations

from collections.abc import Callable

from datasets import Dataset

from satyrn.trainer.unsloth.rl.agent_rl import (
    RolloutFunc,
    build_agent_rollout,
    prepare_agent_rl_dataset,
    reward_agent_run,
)
from satyrn.trainer.unsloth.rl.python_rl import reward_correct_code, to_chat_prompt


def prepare_rl(
    rows: list[dict],
    max_turns: int,
    enable_thinking: bool,
) -> tuple[Dataset, Callable, RolloutFunc | None]:
    """Return (dataset, reward_function, rollout_function) for single-turn or agentic RL rows."""
    if rows and "manifest" in rows[0] and "files" in rows[0]:
        dataset, tasks = prepare_agent_rl_dataset(rows)
        rollout_function = build_agent_rollout(tasks, max_turns, enable_thinking)
        return dataset, reward_agent_run, rollout_function
    dataset = Dataset.from_list(rows).map(to_chat_prompt)
    return dataset, reward_correct_code, None
