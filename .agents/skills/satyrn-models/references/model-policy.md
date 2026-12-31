# Model policy and how to verify it

Two ADRs govern which model may write to a Satyrn repository. They are not the same rule,
and neither is stated in every repo. Read this before you choose a model or add a commit trailer.

## The two records

| Record | Scope | What it says |
|---|---|---|
| `satyrn-agent/docs/adr/0002-frontier-model-consultation.md`, accepted 2026-12-19, PR #76 | Workspace-wide in practice; it supersedes satyrn-agent ADR 0001 | Open-weight models for production inference and model-assisted development and review. A human may consult a frontier-lab model as a last resort, after an open-weight review is complete and worked through. **Coding agent sessions that work directly with the repository must not consult a frontier-lab model, directly or through subagents.** |
| `satyrn-evals/docs/adr/0001-use-open-weight-models.md`, approved 2026-12-06, PR #4 | satyrn-evals | Open-weight models for eval inference, development and review. No frontier consultation carve-out; the strict form. |

"Frontier-lab model" means OpenAI, Anthropic or Google Gemini in both records. DeepSeek and
Kimi are named as **operational review providers** that may change without a new ADR when the
replacement obeys the policy.

## The requirement most people miss

Open weights alone do not prove a use is permitted. Both records require a **licence and
service-terms review recorded beside the model choice**. A record that names only a route label
does not satisfy it, because a reviewer cannot check a licence against a label.

## Name the weights you ran

Answer three questions about your own setup. They work for Ollama, MLX, LM Studio,
llama.cpp, PrismML, vLLM and hosted APIs alike. The policy asks which weights you ran, not
which server loaded them.

1. **What does my tool call the model?** Each has its own vocabulary: `ollama list` or
   `ollama show <tag>`; a Hugging Face repo id plus its quant in LM Studio or MLX; the `.gguf`
   filename and the `general.architecture` value inside it; vLLM's `--model`. A hosted API
   gives you a route name, which is not yet an answer.
2. **Is that a weights name or a route name?** Anything your tool lets you rename is a route:
   an Ollama alias, a display name, vLLM's `--served-model-name`, a gateway capability.
   Follow it until you reach a Hugging Face repo id, a file, or a quant. If the chain ends at
   a route you cannot open, write **unknown**.
3. **What licence covers those weights?** Read it from the source you reached in 1: the model
   card, the GGUF metadata, or `ollama show`. Open weights alone do not prove your use is
   permitted.

`unknown` is an acceptable answer. A guessed name is not: it reads as provenance and no
reviewer can check it.

ADR 0007 in satyrn-evals pins inference **servers** because some weights fail to load on the
pinned upstream build. That is a loading rule. It does not replace the model rule above.

### One worked example

A gateway answers `id: tina4`. That is a route, so it is not yet an answer. Following it reaches
a router alias, then a checkpoint with a named quant. The gateway advertised a context window far
larger than the one its backend actually serves, so the advertised number was wrong too. Both
errors came from accepting a label instead of reading what was behind it.

## Your agent may volunteer more than you meant to share

Harnesses and agents differ widely here. Some will print your home path, hostname, model route,
provider account or key when asked an unrelated question, and some will do it unasked in a
diagnostic block. Treat every tool output as publishable until you have read it.

Do this before anything leaves your machine:

- Paste the command and its result into your draft, then delete every path, host, port, account
  name and secret from the copy. Keep the sentence that states the finding.
- Never commit a configuration file you did not write for this repository. A provider config,
  a harness preset or an env file is yours, not the project's.
- Paste logs and transcripts only after reading them: they carry request headers, model routes
  and account identifiers that are invisible when you wrote them.
- Name a route by its label (`tina4`, `personality`) rather than the address behind it. The
  label is enough for a reviewer to follow your reasoning.
- If a secret is already in a commit, assume it is public and rotate it. Removing the commit is
  not the fix; the value is already read.

The same rule covers other people. Do not record another contributor's account name, machine or
private endpoint in a report, even when they shared it with you in chat.

## What never goes in a record

Model records attract exactly the details that must stay private. Keep these out of every
file, pull request and comment:

- Credential material: keys, tokens, bearer values, passwords, the contents of an env file.
- Network detail: hostnames you use privately, private addresses, ports, firewall or VPN layout.
- Personal data: account names, home paths, machine names that name one person.

State findings by their effect. "The gateway route resolves to a self-hosted Qwen checkpoint"
is reviewable. The address, the port and the account path are not, and they cannot be removed
once pushed. If a value is already in history, treat it as disclosed and rotate it.
## Commit trailers

A trailer must be checkable by a reviewer. Use the model family and provider, not a harness route
name:

```
Model: <family> (<provider or endpoint>)
Harness: DeepSeek Harness
```

`Model: tina4 (c8-tina4)` names a route. Nobody can verify it against a licence, which is the
point of the trailer.

## Per-repo status, read 2026-12-31

| Repo | Stated policy | Where |
|---|---|---|
| satyrn-agent | Yes, strictest form | `docs/adr/0002` |
| satyrn-evals | Yes, strict form | `docs/adr/0001`, linked from `AGENTS.md` |
| satyrn-pi, satyrn-pi-eval-stack | No repo record. Project general rule applies: AI-assisted work welcome, submitter owns every line and has read it before reviewers do | satyrn.ai/get-involved |
| satyrn-models | **Gap.** `AGENTS.md` and this skill state the weights rule, but no ADR here records it | `AGENTS.md`, this file |
| satyrn-website | No repo record yet. `AGENTS.md` points at its own model policy and keeps the weights rule for published copy | `AGENTS.md`, `references/model-policy.md` |

satyrn-models is where the gap matters most: it fine-tunes models and publishes datasets, and no
record yet states which model may write its training code or its dataset builders. The first ADR
here should say so. Until then this reference is the standing rule for the repository.
