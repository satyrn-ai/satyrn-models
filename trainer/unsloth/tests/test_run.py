"""Tests of the model and checkpoint helpers in run.py."""

from pathlib import Path

import peft
import pytest
import safetensors.torch

from satyrn.trainer.unsloth.run import load_adapter_weights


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
