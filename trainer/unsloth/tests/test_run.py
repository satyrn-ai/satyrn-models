"""Tests of the model and checkpoint helpers in run.py."""

from pathlib import Path

import peft
import pytest
import safetensors.torch

from satyrn.trainer.unsloth.run import latest_checkpoint, load_adapter_weights
from satyrn.trainer.unsloth.subprocess_runner import subprocess_run


def test_load_adapter_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The adapter file of the checkpoint directory is loaded into the model."""
    adapter_weights = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": "lora_weights"}
    loaded_paths = []
    applied_state_dicts = []

    def fake_load_file(path: Path) -> dict:
        loaded_paths.append(path)
        return adapter_weights

    def fake_set_peft_model_state_dict(model: object, state_dict: dict) -> None:
        applied_state_dicts.append((model, state_dict))

    monkeypatch.setattr(safetensors.torch, "load_file", fake_load_file)
    monkeypatch.setattr(peft, "set_peft_model_state_dict", fake_set_peft_model_state_dict)
    model = object()
    checkpoint_dir = tmp_path / "checkpoint-100"

    load_adapter_weights(model, str(checkpoint_dir))

    assert loaded_paths == [checkpoint_dir / "adapter_model.safetensors"]
    assert applied_state_dicts == [(model, adapter_weights)]


def test_latest_checkpoint_is_the_last_training_step(tmp_path: Path) -> None:
    """The checkpoint with the highest step number is returned, not the highest name."""
    for step in (90, 500, 100):
        (tmp_path / f"checkpoint-{step}").mkdir(parents=True)

    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint-500"


def test_latest_checkpoint_without_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        latest_checkpoint(tmp_path)


@subprocess_run
def decorated_abs(value: int) -> int:
    return abs(value)


@subprocess_run
def decorated_int(text: str) -> int:
    return int(text)


def test_subprocess_run_returns_the_result() -> None:
    assert decorated_abs(-3) == 3


def test_subprocess_run_raises_the_error_of_the_child() -> None:
    with pytest.raises(ValueError, match="invalid literal"):
        decorated_int("not a number")
