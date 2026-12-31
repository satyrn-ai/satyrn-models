# Instructions for coding agents

Run commands from the repository root. This repository trains models and builds datasets,
so provenance matters here more than in most repositories.

## Skills

Load [Satyrn Models](.agents/skills/satyrn-models/SKILL.md) before you change anything in this
repository, including a one-line fix. It carries the trainer layout, how a training or dataset
change reaches a real run through its TOML config and manifest, the two-stage CI gate with its
CUDA runner rules, and which checks are manual.

- [Architecture](.agents/skills/satyrn-models/references/architecture.md) — builders, datasets
  and training configs, and where a change belongs.
- [CI](.agents/skills/satyrn-models/references/ci.md) — the two stages and their runner rules.
- [Inspect a run](.agents/skills/satyrn-models/references/inspect-a-run.md) — what a run review
  must state, and which skill answers each question.
- [Model policy](.agents/skills/satyrn-models/references/model-policy.md) — name the weights you
  trained or evaluated with, keep the licence review beside it, and what never goes into a record.

Two tool skills sit beside the project skill. They were added by contributors before it existed
and stay separate: one counts tokens, one queries a tracking server, and a task usually needs
one of them. They are tools you reach for, not rules you obey, so they carry no marker.

- [dataset-token-count](.agents/skills/dataset-token-count/SKILL.md) — count trainable tokens in
  a `datasets/` JSONL file. Load it before you state a size in a commit, README or report.
- [mlflow-web](.agents/skills/mlflow-web/SKILL.md) — read runs, metrics, artifacts and chart
  links from the tracking server. It needs the read-only account in `.env`. Ask for it when a
  query fails authentication; never invent a host or a credential.

The 🪐 marker in your harness means the project skill loaded and your agent is working with this
repository as intended. No marker means it did not load: check before you trust the work. These
three are the only skills in this repository. New contributor skills install into your own skill
directory.
