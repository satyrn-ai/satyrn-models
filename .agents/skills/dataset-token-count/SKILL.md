---
name: dataset-token-count
description: Count trainable tokens in CPT, SFT, and agentic SFT JSONL datasets.
---

# Dataset token count

Count the tokens a model learns from in `datasets/` JSONL files (excluding prompts and tool responses) using the Qwen3.8 tokenizer by default (without chat-template special tokens), or another model's tokenizer/template when requested.

## Defaults

- **Tokenizer:** `unsloth/Qwen3.8-27B` (`AutoTokenizer.from_pretrained("unsloth/Qwen3.8-27B")`).
- **Scope:** Raw content tokens only (`add_special_tokens=False`), excluding chat-template wrapper tokens (`<think>`, `<|im_end|>`, `<tool_call>`).
- **Formatting for `datasets/README.md`:** Round to 2 significant figures (`560k`, `1.8M`).

If the user asks for another model's tokenizer or template-wrapped counts, swap the model ID and/or apply `tokenizer.apply_chat_template(...)` split between that model's `response_part` and `instruction_part`.

## Script

```python
from itertools import batched
import json
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen3.8-27B")


def count_lengths(texts):
    """Return token length for each string in texts."""
    lengths = []
    for batch in batched(texts, 256):
        encoded = tokenizer(list(batch), add_special_tokens=False, return_length=True)
        lengths.extend(encoded["length"])
    return lengths


def extract_row_parts(row):
    """Return (prompt_text, completion_text) for a CPT, SFT, or agentic row."""
    if "text" in row:
        return "", row["text"]

    prompt_parts = []
    completion_parts = []
    if row.get("trace"):
        completion_parts.append(row["trace"])

    for message in row.get("prompt") or []:
        if message.get("content"):
            prompt_parts.append(message["content"])

    for message in row["completion"]:
        target = completion_parts if message["role"] == "assistant" else prompt_parts
        if message.get("reasoning_content"):
            target.append(message["reasoning_content"])
        if message.get("content"):
            target.append(message["content"])
        for tool_call in message.get("tool_calls") or []:
            target.append(tool_call["function"]["name"])
            target.append(json.dumps(tool_call["function"]["arguments"]))

    return "\n".join(prompt_parts), "\n".join(completion_parts)


def summarize_rows(rows):
    """Return (row_count, total_tokens, completion_tokens, max_len, mean_len)."""
    pairs = [extract_row_parts(row) for row in rows]
    prompt_texts = [prompt for prompt, _ in pairs]
    completion_texts = [completion for _, completion in pairs]
    prompt_lengths = count_lengths(prompt_texts)
    completion_lengths = count_lengths(completion_texts)
    total_lengths = [p + c for p, c in zip(prompt_lengths, completion_lengths)]
    row_count = len(total_lengths)
    total_tokens = sum(total_lengths)
    completion_tokens = sum(completion_lengths)
    max_len = max(total_lengths, default=0)
    mean_len = round(total_tokens / row_count) if row_count else 0
    return row_count, total_tokens, completion_tokens, max_len, mean_len
```
