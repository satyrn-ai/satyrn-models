"""Tool-calling chat-template rendering and completion parsing in `ToolCallingHuggingFaceAPI`."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import jinja2
import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.model._providers.hf import HuggingFaceAPI
from inspect_ai.tool import ToolCall, ToolInfo, ToolParams
from transformers.utils.chat_template_utils import _compile_jinja_template

from satyrn.trainer.unsloth.eval.inspect_api_tool_calling import ToolCallingHuggingFaceAPI

# The part of Qwen3.8's chat template that renders earlier tool calls, including its check for a name
TOOL_CALL_TEMPLATE = (
    "{%- for message in messages %}{%- for tool_call in message.tool_calls or [] %}"
    "{%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}"
    "{%- if tool_call.name is not defined or tool_call.name is none %}"
    "{{- raise_exception('Tool call is missing a function name.') }}{%- endif %}"
    "<function={{ tool_call.name }}>{%- for key, value in tool_call.arguments | items %}"
    "<parameter={{ key }}>{{ value }}</parameter>{%- endfor %}</function>"
    "{%- endfor %}{%- endfor %}"
)


def render_tool_calls(conversation: list[dict], *args: object, **kwargs: object) -> str:
    """Render as `apply_chat_template` does, with transformers' own compiled template."""
    compiled_template = _compile_jinja_template(TOOL_CALL_TEMPLATE)
    return compiled_template.render(messages=conversation)


def test_tool_calls_render_into_chat_and_parse_with_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render tools via `hf_chat`, skip inspect's `HFHandler`, preserve thinking, and attach parsed calls."""
    raw_completion = (
        '<think>\nplan\n</think>\nReading.\n<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_call>'
    )
    rendered_tools: list[list[ToolInfo]] = []
    generate_tools: list[list[ToolInfo]] = []

    async def fake_hf_generate(self, input_messages, tools, tool_choice, config):
        generate_tools.append(tools)
        self.hf_chat(input_messages, tools)
        return ModelOutput.from_content("huggingface-local", raw_completion)

    def fake_hf_chat(self, messages, tools):
        rendered_tools.append(tools)
        return ""

    monkeypatch.setattr(HuggingFaceAPI, "generate", fake_hf_generate)
    monkeypatch.setattr(HuggingFaceAPI, "hf_chat", fake_hf_chat)
    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    api = ToolCallingHuggingFaceAPI(MagicMock(), tokenizer, enable_thinking=True)
    tools = [ToolInfo(name="read", description="Read a file", parameters=ToolParams())]

    output = asyncio.run(api.generate([ChatMessageUser(content="hi")], tools, "auto", GenerateConfig()))

    assert generate_tools == [[]]
    assert rendered_tools == [tools]
    message = output.choices[0].message
    parsed = [(tool_call.function, tool_call.arguments) for tool_call in message.tool_calls]
    assert parsed == [("read", {"path": "a.py"})]
    assert isinstance(message.content, list)
    assert message.content == [ContentReasoning(reasoning="plan"), ContentText(text="Reading.")]
    assert message.text == "Reading."
    assert output.completion == "Reading."


def test_tool_calls_parse_without_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip tool-call markup from plain string content when thinking is absent."""
    raw_completion = 'Reading.\n<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_call>'

    async def fake_hf_generate(self, input_messages, tools, tool_choice, config):
        return ModelOutput.from_content("huggingface-local", raw_completion)

    monkeypatch.setattr(HuggingFaceAPI, "generate", fake_hf_generate)
    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    api = ToolCallingHuggingFaceAPI(MagicMock(), tokenizer, enable_thinking=False)
    tools = [ToolInfo(name="read", description="Read a file", parameters=ToolParams())]

    output = asyncio.run(api.generate([ChatMessageUser(content="hi")], tools, "auto", GenerateConfig()))

    message = output.choices[0].message
    parsed = [(tool_call.function, tool_call.arguments) for tool_call in message.tool_calls]
    assert parsed == [("read", {"path": "a.py"})]
    assert message.content == "Reading."
    assert output.completion == "Reading."


def test_earlier_tool_calls_render_through_the_chat_template() -> None:
    """Re-render prior tool calls in OpenAI/HF shape so chat templates find their function name."""
    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    tokenizer.apply_chat_template = render_tool_calls
    api = ToolCallingHuggingFaceAPI(MagicMock(), tokenizer, enable_thinking=False)
    tool_call = ToolCall(id="call_1", function="bash", arguments={"command": "ls"})
    messages = [
        ChatMessageUser(content="List the files."),
        ChatMessageAssistant(content="", tool_calls=[tool_call]),
        ChatMessageTool(content="a.py", tool_call_id="call_1", function="bash"),
    ]
    tools = [ToolInfo(name="bash", description="Run a command", parameters=ToolParams())]

    assert api.hf_chat(messages, tools) == "<function=bash><parameter=command>ls</parameter></function>"
    dumped_messages = [message.model_dump(exclude_none=True) for message in messages]
    with pytest.raises(jinja2.exceptions.TemplateError, match="missing a function name"):
        render_tool_calls(dumped_messages)
