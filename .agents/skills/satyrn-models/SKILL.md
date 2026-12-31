---
name: satyrn-models
description: "Required for any work in the satyrn-models repository. Covers the trainer layout, how a training or dataset change reaches a real run through its config and manifest, what CI actually runs and what it never covers, and how the existing token-counting and MLflow skills fit a training review. Use whenever the task changes trainer code, dataset builders, configs, benchmarks or CI here."
---

# 🪐 satyrn-models: how work happens here

Load this skill before you change anything in the repository. `AGENTS.md` is the
index and links here; `README.md` states the training plan and the commands. Read
`trainer/unsloth/src/satyrn/trainer/unsloth/config.py` and `defaults.yaml` for how a
run is configured, then the stage document for what you are touching:
`docs/dataset_formats.md` for data, `docs/trainer_unsloth.md` and
`docs/trainer_tutorial.md` for the trainer.

Models go through three stages that build on one another: continued pretraining,
supervised fine-tuning, then reinforcement learning. A change to one stage's data
or config is a claim about the next stage, so name the stage in the pull request.

## No decision records yet

This repository has no `docs/adr/` directory. Its standing rules are the ones in
its README and its CI: local models for training work, published datasets under the
licences their cards state, and a training run that reports what it used. Check for
a new record before you rely on this reading, and write one when a decision needs to
outlive a pull request.

## Trainer layout

- `trainer/unsloth/src/satyrn/trainer/unsloth/` — the Unsloth trainer package:
  config loading, dataset builders, model loading, the training loop, checkpoint
  handling, logging, evaluation.
- `trainer/unsloth/configs/defaults.yaml` plus `config.py` — one YAML per stage, with
  the CLI overriding it per run. A training change that reaches no config did not
  reach a real run.
- `datasets/<stage>/` — JSONL for CPT, SFT and agentic SFT, with dataset cards that
  state provenance and licence review.

When you change a dataset builder, keep the output shape the loader expects and say
in the pull request which stage it feeds.

## A training claim needs its run record

A result is a number from a named run, not a description of a recipe. The manifest
carries the model identity, base model, dataset identity, training config, evaluation
results and the environment. Report what was measured on the published artifact, and
state what was not tested.

## Never publish private data

Do not put personal information, network detail or credential material in a repository,
a pull request, an issue, a commit message or a comment. That covers account names and home
paths, hostnames, private addresses, ports, keys and tokens. Report a finding by its effect,
not by the value that exposes it: say "the endpoint answered on a private port", not the
address. Redact before you commit, not after a reviewer asks.

Your agent may print your home path, hostname, model route or a key while answering an unrelated question. Read every output before you paste or commit it.
## Read next

| Task | File |
|---|---|
| Where a change goes, the builders, the dataset record, the trainer paths | [references/architecture.md](references/architecture.md) |
| What CI runs, what it never covers, how a change reaches a real run | [references/ci.md](references/ci.md) |
| Reviewing a training run: token counts and MLflow queries | [references/inspect-a-run.md](references/inspect-a-run.md) |
| Choosing a model or agent, adding a commit trailer | [references/model-policy.md](references/model-policy.md) |
