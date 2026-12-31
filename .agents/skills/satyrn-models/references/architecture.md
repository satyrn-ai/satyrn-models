# satyrn-models: how this repository is built

Read this before you change a builder, a dataset or a training config.

## Three parts, one pipeline

```
datasets/            the outputs, with their methodology recorded
corpus_builder/      the builders that produce them (src/satyrn/dataset/)
trainer/unsloth/     Unsloth training configs and evals; notebooks/molab/ for Molab runs
spikes/              time-boxed investigations, not product code
```

The pipeline is: collect inputs → generate a dataset → record its methodology → train →
measure. Each stage has its own directory, and a change belongs to one of them.

## datasets/ is a record, not just files

`datasets/README.md` records the model and prompt revision used to generate each dataset,
with rows, tokens, completion tokens, max and mean per file. That table is the provenance
for every training claim built on a dataset. When you add or regenerate a dataset, update
the table in the same change: rows, tokens, and which model and prompt revision produced
it. A dataset whose methodology is not recorded cannot support a claim about a run.

Datasets are grouped by kind — CPT, SFT, agentic SFT, RL/eval — each under its own
directory with its own README. Token counts come from the Qwen3.8 tokenizer through the
`dataset-token-count` skill; prompts and tool responses are not counted.

## corpus_builder: the builders

| Module | What it generates |
|---|---|
| `dataset/cpt.py` | Continued pretraining datasets |
| `dataset/sft.py` | Supervised fine-tuning datasets (473 lines — the largest builder) |
| `dataset/agentic_sft.py` | Multi-turn agentic SFT datasets |
| `dataset/rl.py` | Testable Python evaluation and RL datasets |
| `dataset/pr_sft/` | Agentic SFT examples from real pull requests: ideas, repo manifests, a Docker runner that runs each PR task against its tests |
| `dataset/ideas.py` | Generate ideas for dataset examples |
| `dataset/inputs/` | Collect inputs: PEP and whatsnew docs, CPython version-change sections, shallow-cloned GitHub repositories with file filtering |
| `dataset/llm/models.py` | Provider-agnostic `Model` interface, providers and a dispatcher |
| `dataset/llm/context.py` | Prompt context: system prompt, reference documents, expected output shape |
| `dataset/harness/pi/harness.py` | A headless Pi process driven over its RPC protocol |
| `dataset/utils/sandbox.py` | Run generated Python in a gVisor-sandboxed Docker container |
| `dataset/utils/container.py` | Docker image build, lifecycle and cleanup |
| `dataset/utils/dataset_io.py` | Shared dataset I/O, progress tracking and CLI output |
| `dataset/viewer/app.py` | Flask viewer for generated JSONL; the backend is intentionally minimal |
| `configs/*.yaml` | Which repositories and documents feed each builder |

Three rules follow from that layout:

- **Generated code runs in the sandbox.** Anything a builder produces that executes, goes
  through `utils/sandbox.py`. Do not eval generated Python in the host process.
- **LLM access goes through the dispatcher.** A builder calls `llm/models.py`, never a
  provider SDK directly. That is what lets a dataset be regenerated with a different model
  and what makes the recorded revision meaningful.
- **Inputs are pinned by manifest.** `inputs/utils.py` loads manifests, and `configs/` names
  the repositories. A dataset built from an unrecorded set of repositories cannot be rebuilt.

## trainer/unsloth and notebooks/molab

`trainer/unsloth/configs/defaults.yaml` holds the training defaults; the tests there cover
run assembly, checkpoint ordering, hub behaviour, the Inspect API and its tool calling, and
scoring. `notebooks/molab/` holds Molab job scripts (for example
`py3.15-qwen4-35b-a3b-agentic.py`). A training change names which path it belongs to; a
config edit is not a builder edit and vice versa.

## spikes/ is allowed to be rough

`spikes/pep750/` is an investigation with its own `pyproject.toml`. Spike code may be quick
and throwaway, but it stays in `spikes/` and does not get imported by a builder. If spike
code earns a place in the pipeline, it moves into `corpus_builder/src/` with tests.

## CI is deliberately narrow

GitHub Actions runs corpus-builder tests only when `corpus_builder/**` changes; dataset-only
changes skip them. So a change that touches both must be linted and tested as a builder
change — do not rely on a dataset-only commit being quiet.
