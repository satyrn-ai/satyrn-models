"""Finished training runs, read from their results/ directory."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import click
import yaml
from inspect_ai.log import read_eval_log

from satyrn.trainer.unsloth.config import StageName
from satyrn.trainer.unsloth.eval.score import eval_scores, satyrn_models_score

MLFLOW_RUN_LINE = re.compile(r"🏃 View run (\S+) at: (\S+)")
CONFIG_BLOCK = re.compile(r"\] - Config:\n(.*?)\n# --- end config ---(?:\n|\Z)", re.DOTALL)


@dataclass
class Checkpoint:
    path: Path
    state: dict[str, Any]
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def is_evaluated(self) -> bool:
        """Return whether the checkpoint has a satyrn_score."""
        return "satyrn_score" in self.scores

    def last_logged(self, key: str) -> float | None:
        """Return the last value of key in the training log."""
        values = [entry[key] for entry in self.state["log_history"] if key in entry]
        return values[-1] if values else None


@dataclass
class Stage:
    @dataclass
    class Config:
        num_train_epochs: int
        learning_rate: float
        mlflow_run_url: str

    name: StageName
    mlflow_run_url: str
    checkpoints: list[Checkpoint]

    @cached_property
    def mlflow_run_id(self) -> str:
        """Return the MLflow run id from the run URL."""
        return self.mlflow_run_url.rsplit("/", 1)[1]

    @property
    def satyrn_scores(self) -> dict[int, float]:
        """Return the satyrn_score of each evaluated checkpoint by its global step."""
        return {
            checkpoint.state["global_step"]: checkpoint.scores["satyrn_score"]
            for checkpoint in self.checkpoints
            if checkpoint.is_evaluated
        }

    @property
    def best_score(self) -> float:
        """Return the highest satyrn_score of the stage."""
        return max(self.satyrn_scores.values())

    def find_checkpoint(self, global_step: int | None) -> Checkpoint | None:
        """Return the stage's checkpoint saved at global_step, or its last one when global_step is None."""
        if global_step is None:
            return self.checkpoints[-1] if self.checkpoints else None
        return next(
            (checkpoint for checkpoint in self.checkpoints if checkpoint.state["global_step"] == global_step), None
        )


@dataclass
class TuningRun:
    @dataclass
    class Config:
        run_name: str
        model_name: str
        peft: dict[str, Any]
        max_seq_length: int
        load_in_4bit: bool
        mlflow_tracking_uri: str
        mlflow_run_url: str
        stages: dict[StageName, Stage.Config]

    run_dir: Path
    config: Config
    stages: list[Stage]
    pre_scores: dict[str, float] = field(default_factory=dict)

    @cached_property
    def mlflow_run_id(self) -> str:
        """Return the MLflow run id from the run URL."""
        return self.config.mlflow_run_url.rsplit("/", 1)[1]

    @property
    def has_scores(self) -> bool:
        """Return whether the untrained model or any checkpoint has been evaluated."""
        return bool(self.pre_scores) or any(
            checkpoint.is_evaluated for stage in self.stages for checkpoint in stage.checkpoints
        )

    def load_scores(self) -> None:
        """Fill the scores of the model from the eval logs of the run."""
        stages_by_name = {stage.name: stage for stage in self.stages}

        for log_path in sorted((self.run_dir / "evals").glob("*.eval")):
            log = read_eval_log(str(log_path), header_only=True)
            if log.status != "success":
                continue

            metadata = log.eval.metadata or {}
            stage_name = metadata.get("stage")
            stage = stages_by_name.get(stage_name)
            checkpoint = stage.find_checkpoint(metadata.get("global_step")) if stage else None

            # Add untrained model scores from the "pre" stage
            if stage_name == "pre":
                scores = self.pre_scores
            elif checkpoint:
                scores = checkpoint.scores
            else:
                continue

            scores.update(eval_scores(log))
            satyrn_score = satyrn_models_score(scores)
            if satyrn_score is not None:
                scores["satyrn_score"] = satyrn_score


def mlflow_run_urls(run_dir: Path) -> dict[str, str]:
    """Return the MLflow run URLs in run.log by run name."""
    return dict(MLFLOW_RUN_LINE.findall((run_dir / "run.log").read_text()))


def find_run_dir(run_id: str) -> Path:
    """Return the run directory of the MLflow run matching run_id."""
    for run_log in sorted(Path("results").glob("*/run.log"), reverse=True):
        run_dir = run_log.parent
        for name, url in mlflow_run_urls(run_dir).items():
            if name == run_id or url.rsplit("/", 1)[1].startswith(run_id):
                return run_dir
    raise click.ClickException(f"No run directory for MLflow run {run_id}")


def load_checkpoint(path: Path) -> Checkpoint:
    return Checkpoint(path, json.loads((path / "trainer_state.json").read_text()))


def load_run_config(run_dir: Path) -> TuningRun.Config:
    """Extract run config and MLflow run URLs from run.log."""
    run_log_path = run_dir / "run.log"
    run_log = run_log_path.read_text()

    # Parse the resolved Config block logged at the start of training
    match = CONFIG_BLOCK.search(run_log)
    if match is None:
        raise click.ClickException(f"No Config block found in {run_log_path}")
    raw = yaml.safe_load(match.group(1))

    # Match each logged MLflow child run back to its stage
    urls = dict(MLFLOW_RUN_LINE.findall(run_log))
    run_name = raw["run_name"]
    stages: dict[StageName, Stage.Config] = {}
    for logged_name, url in urls.items():
        stage_name = logged_name.split("-")[0]
        if logged_name != run_name and stage_name in ("cpt", "sft", "rl") and stage_name in raw:
            stages[stage_name] = Stage.Config(
                num_train_epochs=raw[stage_name].get("num_train_epochs", 1),
                learning_rate=raw[stage_name]["learning_rate"],
                mlflow_run_url=url,
            )

    return TuningRun.Config(
        run_name=run_name,
        model_name=raw["model"]["name"],
        peft=raw["model"]["peft"],
        max_seq_length=raw["max_seq_length"],
        load_in_4bit=raw["model"]["load_in_4bit"],
        mlflow_tracking_uri=raw["mlflow"]["tracking_uri"],
        mlflow_run_url=urls[run_name],
        stages=stages,
    )


def load_run_data(run_dir: Path) -> TuningRun:
    """Load a training run from its run directory."""
    config = load_run_config(run_dir)
    stages = []
    for stage_name, stage_config in config.stages.items():
        checkpoint_paths = (run_dir / "checkpoints" / stage_name).glob("checkpoint-*")
        checkpoints = [load_checkpoint(path) for path in checkpoint_paths]
        checkpoints.sort(key=lambda checkpoint: checkpoint.state["global_step"])
        stages.append(Stage(stage_name, stage_config.mlflow_run_url, checkpoints))
    run = TuningRun(run_dir, config, stages)
    run.load_scores()
    return run
