# Model training

Use the `satyrn-unsloth` package to fine-tune models with Unsloth.

## Install

Prerequisites:
- make sure you have a Python version matching `>=3.13.9,<3.15`
- make sure you have an Nvidia driver for CUDA 13, CUDA 12.8 is not supported

From the repository root, install the workspace with the versions pinned in `uv.lock`:

```sh
uv sync --locked
uv run satyrn-unsloth --help
```

`--locked` fails instead of re-resolving if `uv.lock` is out of date, so every machine trains with the same versions.

### Changing dependencies

Each package declares its dependencies in its own `pyproject.toml`; `uv.lock` pins them for the whole repository.

- Add a dependency: `uv add --package satyrn-unsloth PACKAGE` (or `--package satyrn-corpus-builder`).
- Change a pinned version, such as `unsloth` or `torch`: edit the pin in `trainer/unsloth/pyproject.toml`, then run `uv lock`.

Commit `uv.lock` together with the `pyproject.toml` change; CI fails if they don't match. Before merging a change
to the training stack, check it on a GPU with the Molab notebook (see [trainer_molab.md](trainer_molab.md#testing-a-dependency-change)).

### MoE models

With Unsloth 2026.11.5, Mellum2.1 needs `UNSLOTH_BLOCK_MOE=outside`. Without it, training runs out of GPU memory at
the first CPT step on an A100 80 GB and an RTX PRO 6000 96 GB, with this error:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.12 GiB. GPU 0 has a total capacity of ...
```

If you see this error with Mellum or another MoE model, set the flag before training:

```sh
export UNSLOTH_BLOCK_MOE=outside
```

## Run a fine-tuning experiment

Pass the name of an experiment config to `satyrn-unsloth`.

```sh
satyrn-unsloth --config-name experiment/pep750-qwen2.5-0.5b
```

In experiment config `py3.15` you can swap the model with `model=`, naming any config in 
`trainer/unsloth/configs/model`:

```sh
satyrn-unsloth --config-name experiment/py3.15 model=qwen3.6-27b
```

Anything set in the experiment config can be overridden on the same line:

```sh
satyrn-unsloth --config-name experiment/py3.15 model=qwen3-coder-30b-a3b model.load_in_4bit=true cpt.batch_size=2
```

## Publish a model

Set `push_to_hub=true` to upload the merged 16-bit model and a `q4_k_m` GGUF after training.
By default, the merged model goes to `$HF_USERNAME/<base model name>`; set
`push_to_hub_path=organization/repo` to choose another repository. The GGUF goes to the same
repository name with `-GGUF` appended. Publishing requires `HF_TOKEN` with write access.
