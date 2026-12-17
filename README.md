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

Clone the repository and install the trainer and dataset builder.

```shell
git clone https://github.com/satyrn-ai/satyrn-models.git
cd satyrn-models
uv pip install -e trainer/unsloth/ -e corpus_builder/
```

### Training

Run a preconfigured fine-tuning experiment or evaluate saved checkpoints.

```shell
satyrn-unsloth --config-name experiment/py3.15-qwen3.8-27b-agentic
satyrn-model-eval --help
```

### Dataset generation

Generate synthetic training datasets or inspect them in the browser.

```shell
satyrn-dataset --help
satyrn-dataset viewer datasets/python3.15/sft4.jsonl
```

To generate tested examples from library documentation, see [the library SFT workflow](docs/dataset_generator.md#library-documentation-sft), including how to add another library.

## Documentation

1. Fine-tuning tutorial - see [docs/trainer_tutorial.md](docs/trainer_tutorial.md).
2. Generating datasets - see [docs/dataset_generator.md](docs/dataset_generator.md).
3. Fine-tuning models - see [docs/trainer_unsloth.md](docs/trainer_unsloth.md).

---

<p>
  <a href="https://satyrn.ai/"><img src="https://raw.githubusercontent.com/satyrn-ai/satyrn-models/main/trainer/unsloth/src/satyrn/trainer/unsloth/model_card/satyrn-graphic-dark.svg" alt="Satyrn"></a>
  <em>AI Our Way.</em>
</p>
