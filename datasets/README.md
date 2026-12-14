# Datasets

This table records the methodology used to generate each dataset: model and prompt revision.

## Continued Pretraining (CPT)

| File                   | Rows | Tokens | Completion[^1] | Max[^2] | Mean[^3] | Notes                                                                                                                                        |
|------------------------|------|--------|----------------|---------|----------|----------------------------------------------------------------------------------------------------------------------------------------------|
| `python3.14/cpt.jsonl` | 143  | 430k   | 430k   | 45k  | 3k | Based on CPython documentation - only sections changed with this Python version were extracted.                                              |
| `python3.15/cpt.jsonl` | 154  | 650k   | 650k   | 100k | 4k | As above.                                                                                                                                    |
| `cpt/web.jsonl` | 1402 | 2.9M | 2.9M | 250k | 2k | Curated Python and Markdown files from web GitHub repositories. |
| `cpt/datasci.jsonl` | 1208 | 3.2M | 3.2M | 180k | 3k | Curated Python and Markdown files from data science GitHub repositories. |
| `cpt/misc.jsonl` | 336 | 1.1M | 1.1M | 61k | 3k | Curated Python and Markdown files from CLI, testing, and CPython stdlib repositories. |

## Supervised Fine-Tuning (SFT)

| File                   | Rows | Tokens | Completion[^1] | Max[^2] | Mean[^3] | Generator         | Notes                                                                                                                                        |
|------------------------|------|--------|----------------|---------|----------|-------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| `python3.14/sft.jsonl` | 1537 | 700k   | 650k   | 2k   | 1k | deepseek-v4-flash | Using code from [PR #19], which improves the `trace` field holding the model's reasoning. |
| `python3.15/sft.jsonl` | 1511 | 800k   | 750k   | 2k   | 1k | deepseek-v4-pro   | **DEPRECATED**. The `trace` field describes the example, not reasoning in the first person.                                                 |
| `python3.15/sft2.jsonl` | 1902 | 1.8M  | 1.7M   | 4k   | 1k | deepseek-v4-flash | -                                                                                                                                            |
| `python3.14/sft4.jsonl` | 1137 | 610k | 570k | 2k | 1k | deepseek-v4-pro | Combined `python3.14/sft.jsonl` + `python3.14/sft-PEP750.jsonl` with each trace rewritten to reason through the solution step by step. Rows that failed the previous Python version check were dropped. |
| `python3.15/sft4.jsonl` | 2268 | 1.4M | 1.3M | 2k | 1k | deepseek-v4-pro | As above, from `python3.15/sft2.jsonl` + `python3.15/sft.jsonl`. |
| `python3.14/sft4.1.jsonl` | 287 | 200k | 190k | 2k | 1k | deepseek-v4-pro | Regenerated from the rows dropped from `python3.14/sft4.jsonl`, using code from [PR #91]. |
| `python3.15/sft4.1.jsonl` | 611 | 440k | 420k | 2k | 1k | deepseek-v4-pro | As above. |
| `python3.14/sft4.2.jsonl` | 246 | 150k | 130k | 2k | 1k | deepseek-v4-flash | Rows generated from new ideas to expand the dataset, using code from [PR #91]. |
| `python3.15/sft4.2.jsonl` | 545 | 350k | 310k | 2k | 1k | deepseek-v4-flash | As above. |
| `python3.14/sft-agentic.jsonl` | 696 | 2.7M | 1.9M | 16k | 4k | deepseek-v4-flash, deepseek-v4-pro | Using code from [PR #79]. Tasks written by deepseek-v4-flash and solved by deepseek-v4-pro in the Pi coding agent. C API topics skipped. Rows over 16k tokens or 20 tool calls were removed. |
| `python3.15/sft-agentic.jsonl` | 873 | 3.2M | 2.1M | 16k | 4k | deepseek-v4-flash, deepseek-v4-pro | As above. |
| `sft/pr_sft_mlflow.jsonl` | 97 | 3.9M | 1.2M | 94k | 41k | deepseek-v4-flash, deepseek-v4-pro | Generated with `satyrn-dataset pr-sft`. Test-driven tasks from merged MLflow pull requests, written by deepseek-v4-flash and solved by deepseek-v4-pro in the Pi coding agent. |
| `sft/pr_sft_fastapi.jsonl` | 52 | 3.1M | 1.2M | 120k | 60k | deepseek-v4-flash, deepseek-v4-pro | As above, from FastAPI pull requests. |
| `sft/pr_sft_httpx.jsonl` | 88 | 3.9M | 1.2M | 120k | 44k | deepseek-v4-flash, deepseek-v4-pro | As above, from HTTPX pull requests. |
| `Nemotron-SFT-Agentic-v2/sft-search-programming.jsonl` | 112 | 1.1M | 510k | 16k | 10k | - | Programming/CS subset of Nemotron-SFT-Agentic-v2 search trajectories; see [Nemotron]. |
| `opencode-reasoning/sft-max16k-split01..30.jsonl` | 7405 | 60M | 57M | 16k | 8k | - | 30 splits (~2.0M tokens each) from OpenCodeReasoning, rows <= 16,384 tokens. |
| `opencode-reasoning/sft-over16k-split01..05.jsonl` | 595 | 10M | 9.8M | 20k | 17k | - | 5 splits (~2.0M tokens each) from OpenCodeReasoning, rows > 16,384 tokens. |

[^1]: Tokens the model learns from, counted with the Qwen3.8 tokenizer (`add_special_tokens=False`). They exclude the prompts and tool results.

[^2]: Sequence length of the longest row.

[^3]: Average row sequence length.

[PR #19]: https://github.com/satyrn-ai/satyrn-models/pull/19
[PR #79]: https://github.com/satyrn-ai/satyrn-models/pull/79
[PR #91]: https://github.com/satyrn-ai/satyrn-models/pull/91
[Nemotron]: Nemotron-SFT-Agentic-v2/README.md
