<p align="center">
  <a href="https://satyrn.ai/"><img src="https://raw.githubusercontent.com/satyrn-ai/satyrn-models/main/trainer/unsloth/src/satyrn/trainer/unsloth/model_card/horizontal-dark-mode.svg" alt="Satyrn"></a>
</p>

# satyrn-models

Fine-tuning pipeline for SatyrnAI models.

Open-source datasets, training pipelines, and benchmarks for fine-tuning local coding models. We focus on teaching compact models new Python versions and agentic coding workflows so they stay fast, capable, and runnable on your own hardware.

## Training plan

Models go through three training stages, building on one another:

1. **CPT** (Continued Pretraining) - train on raw text.
2. **SFT** (Supervised Fine-Tuning) - train on prompt/response pairs.
3. **RL** (Reinforcement Learning) - train on a reward signal.

## Quickstart

### Install

Clone the repository and install the trainer, the dataset builder and the dev tools (pytest, ruff)
into `.venv`, with the versions pinned in `uv.lock`.

```shell
git clone https://github.com/satyrn-ai/satyrn-models.git
cd satyrn-models
uv sync
```

After changing dependencies in any `pyproject.toml`, run `uv lock` and commit the updated `uv.lock`.

### Training

Run a preconfigured fine-tuning experiment or evaluate saved checkpoints.

```shell
uv run satyrn-unsloth --config-name experiment/py3.15-qwen3.8-27b-agentic
uv run satyrn-model-eval --help
```

### Dataset generation

Generate synthetic training datasets or inspect them in the browser.

```shell
uv run satyrn-dataset --help
uv run satyrn-dataset viewer datasets/python3.15/sft4.jsonl
```

## Documentation

1. Fine-tuning tutorial - see [docs/trainer_tutorial.md](docs/trainer_tutorial.md).
2. Generating datasets - see [docs/dataset_generator.md](docs/dataset_generator.md).
3. Fine-tuning models - see [docs/trainer_unsloth.md](docs/trainer_unsloth.md).

---

<p>
  <a href="https://satyrn.ai/"><img src="https://raw.githubusercontent.com/satyrn-ai/satyrn-models/main/trainer/unsloth/src/satyrn/trainer/unsloth/model_card/satyrn-graphic-dark.svg" alt="Satyrn"></a>
  <em>AI Our Way.</em>
</p>
