"""`ToolCallingHuggingFaceAPI`: tool-calling workaround for upstream `inspect_ai` (`0.3.290`-`0.3.292`).

Workaround for two bugs in `inspect_ai`'s `HuggingFaceAPI` (`src/inspect_ai/model/_providers/hf.py` and
`util/hf_handler.py`) that break multi-turn tool calling with HF chat templates:

1. Rendering tool-call history (`hf.py:_apply_chat_template` / `hf_chat`):
   `model_dump(exclude_none=True)` passes inspect_ai's flat tool call (`{"id", "function": "<name>", "arguments"}`)
   directly to `tokenizer.apply_chat_template()`. HF chat templates (Qwen 3.6/3.8, Mellum, Gemma 4, Ornith) expect
   OpenAI-style `{"type": "function", "id", "function": {"name", "arguments"}}`. `hf.py` only special-cases `"qwen"`
   with `inspect_tools_to_string()` (markdown JSON blocks, wrong for Qwen 3.6/3.8 XML) and converts nothing else.
2. Parsing tool calls (`hf_handler.py:parse_tool_call_content` / `model_specific_tool_parse`):
   `HFHandler` runs `json.loads()` unconditionally on `<tool_call>` bodies, rejects empty `{}` arguments, and has no
   parser for XML (`<function=...><parameter=...>`) or Gemma 4 (`<|tool_call>call:...<tool_call|>`) formats.

To upstream: normalize dumped `tool_calls` to OpenAI/HF shape in `HuggingFaceAPI._apply_chat_template()`, and add
XML / Gemma 4 parsing (and allow empty `{}` arguments) in `HFHandler` (or allow injecting a custom `ChatAPIHandler`).
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

from inspect_ai.model import ContentText

from satyrn.trainer.unsloth.eval.agent_eval.tool_calls import parse_tool_calls
from satyrn.trainer.unsloth.eval.inspect_api import InMemoryHuggingFaceAPI

if TYPE_CHECKING:
    from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
    from inspect_ai.tool import ToolChoice, ToolInfo
    from torch.nn import Module
    from transformers import PreTrainedTokenizerBase

render_tools_var: ContextVar[list[ToolInfo] | None] = ContextVar("render_tools", default=None)


def format_tool_call(tool_call: dict) -> dict:
    """Return a single tool call in the OpenAI/HF chat-template structure."""
    if isinstance(tool_call.get("function"), dict):
        return tool_call
    arguments = tool_call.get("arguments") or {}
    return {
        "type": "function",
        "id": tool_call.get("id"),
        "function": {"name": tool_call["function"], "arguments": arguments},
    }


def standard_tool_calls(messages: list[dict]) -> list[dict]:
    """Return messages with each tool call reshaped for Hugging Face chat templates."""
    converted_messages: list[dict] = []
    for message in messages:
        tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
        if tool_calls:
            formatted_calls = [format_tool_call(tool_call) for tool_call in tool_calls]
            message = message | {"tool_calls": formatted_calls}
        converted_messages.append(message)
    return converted_messages


class ToolCallingHuggingFaceAPI(InMemoryHuggingFaceAPI):
    """`InMemoryHuggingFaceAPI` subclass adding HF chat-template tool rendering and parsing."""

    def __init__(self, model: Module, tokenizer: PreTrainedTokenizerBase, enable_thinking: bool) -> None:
        super().__init__(model, tokenizer, enable_thinking)
        original_apply_chat_template = self.tokenizer.apply_chat_template

        def apply_chat_template_with_standard_tool_calls(conversation: list[dict], *args: object, **kwargs: object):
            normalized_conversation = standard_tool_calls(conversation)
            return original_apply_chat_template(normalized_conversation, *args, **kwargs)

        self.tokenizer.apply_chat_template = apply_chat_template_with_standard_tool_calls

    async def generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> ModelOutput:
        """Generate via `InMemoryHuggingFaceAPI`, bypassing `HFHandler` and parsing tool calls natively."""
        token = render_tools_var.set(tools)
        try:
            output = await super().generate(input, [], tool_choice, config)
        finally:
            render_tools_var.reset(token)

        if not tools:
            return output

        answer, tool_calls = parse_tool_calls(output.completion, tools)
        output.completion = answer
        if output.choices:
            message = output.choices[0].message
            if isinstance(message.content, list):
                updated_content = [
                    ContentText(text=answer) if isinstance(part, ContentText) else part for part in message.content
                ]
                message.content = updated_content
            else:
                message.content = answer
            if tool_calls:
                message.tool_calls = tool_calls
        return output

    def hf_chat(self, messages: list[ChatMessage], tools: list[ToolInfo]) -> str:
        """Render the chat with the tools of the active `generate` call."""
        effective_tools = tools or render_tools_var.get() or []
        return super().hf_chat(messages, effective_tools)
