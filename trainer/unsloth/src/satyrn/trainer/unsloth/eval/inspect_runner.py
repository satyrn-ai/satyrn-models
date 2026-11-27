"""Run inspect_ai evals against a live (model, tokenizer) pair and log their metrics to MLflow."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import inspect_ai
import mlflow
from inspect_ai.model import GenerateConfig, Model
from inspect_evals.humaneval import humaneval

from satyrn.trainer.unsloth.eval.agent_eval.inspect_task import agent_eval
from satyrn.trainer.unsloth.eval.python_eval import python_eval
from satyrn.trainer.unsloth.eval.utils import model_in_inference_mode

if TYPE_CHECKING:
    from pathlib import Path

    from inspect_ai.log import EvalLog
    from torch.nn import Module
    from transformers import PreTrainedTokenizerBase

# Stops inspect_ai.eval() resetting the root logger to WARNING on its first call
os.environ.setdefault("INSPECT_LOG_LEVEL", "NOTSET")


def run_eval_suite(
    model: Module, tokenizer: PreTrainedTokenizerBase, metadata: dict[str, Any], log_dir: Path
) -> list[EvalLog]:
    """Run HumanEval, PythonEval, and AgentEval against a live model, storing metadata in the eval logs."""
    # Lazy import to allow Unsloth patching of Torch and Transformers
    from satyrn.trainer.unsloth.eval.inspect_api_tool_calling import ToolCallingHuggingFaceAPI

    api = ToolCallingHuggingFaceAPI(model, tokenizer, enable_thinking=False)
    eval_model = Model(api, GenerateConfig(max_tokens=4096, max_connections=8))
    with model_in_inference_mode(model), eval_model:
        logs = inspect_ai.eval(
            [humaneval(sandbox="local"), python_eval()],
            model=eval_model,
            log_dir=str(log_dir),
            metadata=metadata,
            max_samples=8,
            display="plain",
        )
        # 4 samples at a time: no slower than 8 (batches pad to their longest sample), and a lower memory peak
        agent_logs = inspect_ai.eval(
            agent_eval(),
            model=eval_model,
            log_dir=str(log_dir),
            metadata=metadata,
            max_samples=4,
            display="plain",
        )
    return logs + agent_logs


def log_eval_metrics(logs: list[EvalLog], step: int, run_id: str | None = None) -> None:
    """Log the metrics of the eval logs to an MLflow run, the active one when run_id is None."""
    # Per-PEP scores stay in the printed results table only
    mlflow.log_metrics(
        {
            f"{log.eval.task_display_name}_{score.name}_{metric_name}": metric.value
            for log in logs
            if log.results
            for score in log.results.scores
            for metric_name, metric in score.metrics.items()
            if metric.params.get("group_key") != "pep"
        },
        step=step,
        run_id=run_id,
    )
