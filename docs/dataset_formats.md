# Dataset formats

Training datasets are stored as JSONL files under `datasets/` (see [datasets/README.md](../datasets/README.md) for the full list). 

Each file uses one of three schemas:

- **[CPT](#cpt)** — raw text documents for continual pretraining
- **[SFT](#sft)** — single-turn prompt and completion pairs, with optional reasoning traces
- **[Agentic SFT](#agentic-sft)** — multi-turn trajectories with tool definitions and tool responses

Any extra metadata fields sit at the top level of each JSON object (there is no nested `metadata` sub-object) and are ignored during training.

> [!IMPORTANT]
> We plan to move datasets from Git LFS in this repo to HuggingFace, and may switch to Parquet when the files get larger.

## CPT

Plain text documents (`python3.*/cpt.jsonl`, `cpt/*.jsonl`):

```json
{
  "text": "What's New In Python 3.15\n..."
}
```

Metadata (not used in training):

```javascript
{
  "filename": "whatsnew/3.15.rst"        // Source document or file path
}
```

## SFT

Single-turn prompt/completion with optional `trace` reasoning (`python3.*/sft*.jsonl`, `opencode-reasoning/*.jsonl`):

```json
{
  "prompt": [
    {"role": "user", "content": "Write a PEP 750 template string example..."}
  ],
  "trace": "PEP 750 adds template strings using t\"...\". Let's...",
  "completion": [
    {"role": "assistant", "content": "Here is an example:\n```python\n...```"}
  ]
}
```

Metadata (not used in training):

```javascript
{
  "filename": "PEP750.rst",              // Source doc filename the idea came from
  "pep": "750",                          // PEP number, if from a PEP doc
  "python_version": "3.15",              // Target Python version
  "idea": "...",                         // Generated task idea description
  "code": "...",                         // Verified reference Python script
  "test_code": "...",                    // Optional assertion tests run against `code`
  "expected_output": "..."               // Verified stdout/stderr from running `code`
}
```

## Agentic SFT

Multi-turn trajectories with `tools` and `tool` responses (`python3.*/sft-agentic.jsonl`, `Nemotron-SFT-Agentic-v2/*.jsonl`):

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
      }
    }
  ],
  "prompt": [
    {"role": "system", "content": "You are a coding assistant..."},
    {"role": "user", "content": "Fix the failing test in /workspace..."}
  ],
  "completion": [
    {
      "role": "assistant",
      "reasoning_content": "Let's inspect the workspace first.",
      "tool_calls": [
        {
          "id": "call_00",
          "type": "function",
          "function": {"name": "bash", "arguments": {"command": "pytest"}}
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "call_00",
      "content": "1 failed..."
    },
    {
      "role": "assistant",
      "reasoning_content": "The test fails because...",
      "content": "Updated `app.py` and verified all tests pass."
    }
  ]
}
```

Metadata (not used in training):

```javascript
{
  "filename": "PEP750.rst",              // Source doc filename the idea came from
  "pep": "750",                          // PEP number, if from a PEP doc
  "python_version": "3.15",              // Target Python version
  "idea": "...",                         // Generated idea the example was based on
  "task_file": "app.py",                 // Filename of the solution file in the workspace
  "initial": "...",                      // Starter file content (empty string if none)
  "solution": "...",                     // Reference solution file content
  "agent_solution": "...",               // Agent's final `task_file` content
  "tests": "..."                         // Pytest suite content used to verify solutions
}
```
