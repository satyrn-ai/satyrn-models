# satyrn-models: CI and reaching a real run

## What CI runs

`.github/workflows/ci.yml` runs on every pull request and again when it merges to
`main`. Three jobs, no path filters, so a change anywhere runs all three.

| Job | What it runs | Environment |
|---|---|---|
| `lint` | `ruff check` and `ruff format --check` over `trainer` and `corpus_builder` | ubuntu-latest, ruff 0.17.5 through pipx |
| `test` | `pytest -v` after installing both modules as editable with `[dev]` extras | ubuntu-latest, uv, Python 3.13, checkout with `lfs: true` |
| `frontend` | `npx tsc --noEmit`, then `npm test` in `corpus_builder/frontend` | ubuntu-latest, Node 22 |

CI does not train a model and does not touch a GPU runner. Nothing in this workflow
proves that a training run works.

## What CI does not cover

- A training run of any length. `trainer/unsloth/pytest.ini` sets `addopts = -m "not
  gpu and not slow"`, so GPU and slow tests are deselected by default. Run them
  yourself with `-m gpu` or `-m slow` when your change touches training, and say which
  you ran.
- Dataset builds. Builders run locally through the `satyrn-dataset` commands in
  [architecture.md](architecture.md).
- Anything under `notebooks/molab`, `spikes/pep750` or `trainer/trl`. CI lints
  `trainer` as a directory, but these paths have no test job of their own.

The runner difference matters for a claim. A test that passes on `ubuntu-latest` says
nothing about CUDA behaviour; a CUDA run you made locally says nothing about the
runner. State the hardware with the result.

## How a training change reaches a real run

1. Change the builder or the training code.
2. Change the config that uses it in the same pull request, otherwise the change has
   not reached a run: trainer defaults live in `trainer/unsloth/configs/defaults.yaml`,
   dataset inputs in `corpus_builder/configs/<name>/`.
3. Build or rebuild the dataset it feeds, with `satyrn-dataset build-<stage>`.
4. Run the training command yourself and record the command, the config and the commit
   it ran from, so a reviewer can repeat it.
5. Record what you measured through [mlflow-web](../../mlflow-web/SKILL.md), and name
   the weights through [model-policy.md](model-policy.md).
