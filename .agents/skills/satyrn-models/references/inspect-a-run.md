# satyrn-models: inspecting a training run

Two skills already in this repository do the mechanical work. Use them instead of
writing one-off scripts.

## Count trainable tokens

`.agents/skills/dataset-token-count/SKILL.md` counts trainable tokens in the CPT,
SFT and agentic SFT JSONL datasets with the Qwen3.8 tokenizer by default, without
counting prompts or tool responses. Use it when you compare dataset sizes, set a
training budget, or check that a builder changed the token volume you expect.

## Query MLflow

`.agents/skills/mlflow-web/SKILL.md` covers the read-only REST API at
`https://mlflow.satyrn.ai`, with `source .env` first for
`MLFLOW_READONLY_USERNAME` and `MLFLOW_READONLY_PASSWORD`, both set in `.env.example`. It fetches `train.log`
and `evals.zip`, builds metric, loss-curve and eval-chart links, and reads training
metrics from the artifacts. Use it to find a run, read its metrics, or link a chart
in a report.

The skill works only for someone who holds the read-only account. When `.env` carries no
password, ask the user for it — the skill gives the wording to use. Do not invent a host, a port
or a credential to make a query succeed, and never put one in a record.

The API is read-only. Never attempt a write, an update or a delete against it.

## What a run review should say

State the run id, the base model, the dataset and its token count, the config that
produced it, the metric with its value, and the hardware it was measured on. Say
what was not measured. A number without a run behind it is not evidence.
