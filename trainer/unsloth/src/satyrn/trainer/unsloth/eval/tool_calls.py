"""Parse tool calls from a raw completion in the native format of each model family we train."""

from __future__ import annotations

import json
import re
import uuid
from typing import TYPE_CHECKING, Literal

from inspect_ai.tool import ToolCall

if TYPE_CHECKING:
    from inspect_ai.tool import ToolInfo

TAGGED = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
GEMMA = re.compile(r"<\|tool_call>call:([\w.-]+)(\{.*?\})<tool_call\|>", re.DOTALL)
XML_FUNCTION = re.compile(r"<function=([\w.-]+)>(.*?)</function>", re.DOTALL)
XML_PARAMETER = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
GEMMA_STRING = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)
GEMMA_KEY = re.compile(r"([{,])\s*([A-Za-z_][\w.-]*)\s*:")


def make_tool_call(function: str, arguments: dict | None, error: str | None = None) -> ToolCall:
    """Return a ToolCall with a generated id.

    When `error` is set, `parse_error` is populated so unparseable model output is counted as an
    invalid call and returned to the model rather than crashing.

    Examples:
        `make_tool_call("read", {"path": "a.py"})`
        `make_tool_call("unknown", None, "could not parse tool call")`
    """
    return ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", function=function, arguments=arguments or {}, parse_error=error)


JsonType = Literal["string", "integer", "number", "boolean", "array", "object", "null"]
ParamTypes = dict[str, dict[str, JsonType | None]]


def param_types(tools: list[ToolInfo] | None) -> ParamTypes:
    """Each tool's declared JSON type per parameter, None where the schema gives no single type."""
    types: ParamTypes = {}
    for tool in tools or []:
        properties = tool.parameters.properties
        types[tool.name] = {name: p.type if isinstance(p.type, str) else None for name, p in properties.items()}
    return types


def parse_xml_value(raw_value: str, declared_type: JsonType | None) -> object:
    """Convert raw_value to declared_type, or return raw_value unchanged if it does not parse."""
    if declared_type == "string":
        return raw_value
    if declared_type is not None or raw_value[:1] in "[{":
        try:
            return json.loads(raw_value)
        except json.JSONDecodeError:
            pass
    return raw_value


def parse_tagged_call(body: str, types: ParamTypes) -> ToolCall:
    """Parse a `<tool_call>` body in XML (`<function=...>`) or JSON format."""
    body = body.strip()
    if function := XML_FUNCTION.search(body):
        declared = types.get(function.group(1), {})
        params = {
            name: parse_xml_value(value, declared.get(name)) for name, value in XML_PARAMETER.findall(function.group(2))
        }
        return make_tool_call(function.group(1), params)
    try:
        data = json.loads(body)
        return make_tool_call(str(data["name"]), data.get("arguments") or {})
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        return make_tool_call("unknown", None, f"could not parse tool call: {error}")


def parse_gemma_call(function_name: str, body: str) -> ToolCall:
    """Parse a Gemma 4 tool call whose body is a map with bare keys and `<|"|>`-delimited strings."""
    strings: list[str] = []

    def stash(match: re.Match) -> str:
        strings.append(match.group(1))
        return f"\x00{len(strings) - 1}\x00"

    text = GEMMA_KEY.sub(r'\1"\2":', GEMMA_STRING.sub(stash, body))
    text = re.sub(r"\x00(\d+)\x00", lambda m: json.dumps(strings[int(m.group(1))]), text)
    try:
        return make_tool_call(function_name, json.loads(text))
    except json.JSONDecodeError as error:
        return make_tool_call(function_name, None, f"could not parse tool call arguments: {error}")


def parse_tool_calls(text: str, tools: list[ToolInfo] | None = None) -> tuple[str, list[ToolCall]]:
    """The completion's text outside its tool calls, and the calls in the order written.

    `tools` are the tools offered for the turn; their schemas type the values of XML-format calls.
    """
    types = param_types(tools)
    found = [(m.start(), m.end(), parse_tagged_call(m.group(1), types)) for m in TAGGED.finditer(text)]
    found += [(m.start(), m.end(), parse_gemma_call(m.group(1), m.group(2))) for m in GEMMA.finditer(text)]
    found.sort(key=lambda item: item[0])
    content, last = [], 0
    for start, end, _ in found:
        content.append(text[last:start])
        last = end
    content.append(text[last:])
    return "".join(content).strip(), [call for _start, _end, call in found]
