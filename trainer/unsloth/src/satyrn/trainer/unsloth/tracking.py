"""Experiment tracking helpers for MLflow parameter, version, and dataset logging."""

from __future__ import annotations

import logging
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
from git import Repo
from mlflow.utils.git_utils import get_git_branch, get_git_commit
from mlflow.utils.mlflow_tags import MLFLOW_GIT_BRANCH, MLFLOW_GIT_COMMIT, MLFLOW_GIT_DIRTY

from satyrn.trainer.unsloth.config import ExperimentConfig

if TYPE_CHECKING:
    from torch.nn import Module
    from transformers import Trainer

logger = logging.getLogger(__name__)


def log_run_params(config: ExperimentConfig) -> None:
    """Log base model and LoRA configuration parameters to the active MLflow run."""
    mlflow.log_params(
        {
            "base_model": config.model.name,
            "lora_rank": config.model.peft.r,
            "lora_alpha": config.model.peft.lora_alpha,
            "lora_dropout": config.model.peft.lora_dropout,
            "lora_targets": ",".join(config.model.peft.target_modules or []),
            "finetune_attention_modules": config.model.peft.finetune_attention_modules,
            "finetune_mlp_modules": config.model.peft.finetune_mlp_modules,
            "finetune_language_layers": config.model.peft.finetune_language_layers,
            "finetune_vision_layers": config.model.peft.finetune_vision_layers,
            "finetune_audio_layers": config.model.peft.finetune_audio_layers,
        }
    )


def log_model_params(model: Module) -> None:
    """Log trainable parameter counts and torch/CUDA versions once per run."""
    import torch

    active_run = mlflow.active_run()
    existing_params = mlflow.get_run(active_run.info.run_id).data.params
    if "params_train" in existing_params:
        return

    trainable_params, all_params = model.get_nb_trainable_parameters()
    trainable_percentage = 100 * trainable_params / all_params
    logger.info("Trainable params: %s", f"{trainable_params:,}")
    logger.info("All params: %s", f"{all_params:,}")
    logger.info("Trainable: %.4f%%", trainable_percentage)
    mlflow.log_params(
        {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "params_train": trainable_params,
            "params_total": all_params,
            "params_train_pct": trainable_percentage,
        }
    )


def log_dataset_params(dataset_path: str | list[str], trainer: Trainer) -> None:
    """Record the stage's dataset path and training row count on the active MLflow run."""
    mlflow.log_params({"dataset_path": dataset_path, "dataset_train_rows": len(trainer.train_dataset)})


def log_code_version() -> None:
    """Log the git state of the code and attach the installed packages to the run."""
    code_dir = str(Path(__file__).parent)
    branch, commit = get_git_branch(code_dir), get_git_commit(code_dir)
    dirty = Repo(code_dir, search_parent_directories=True).is_dirty()

    logger.info("Git branch %s, commit %s, uncommitted changes: %s", branch, commit, dirty)
    mlflow.set_tags({MLFLOW_GIT_BRANCH: branch, MLFLOW_GIT_COMMIT: commit, MLFLOW_GIT_DIRTY: str(dirty)})

    packages = sorted(f"{package.metadata['Name']}=={package.version}" for package in distributions())
    mlflow.log_text("\n".join(packages), "pip-freeze.txt")
