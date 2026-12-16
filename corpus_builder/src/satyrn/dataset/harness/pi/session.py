"""Convert between SFT dataset rows and Pi sessions or rendered payloads."""

import json
import uuid
from datetime import UTC, datetime
from typing import Any, NotRequired, TypedDict

from satyrn.dataset.utils.generation import ChatMessage, SftRow


class PiSessionEntry(TypedDict):
    """An entry in a Pi JSONL session file."""

    type: str
    id: str
    parentId: NotRequired[str | None]
    message: NotRequired[dict[str, Any]]


type PiSession = list[PiSessionEntry]


def to_pi_session(row: SftRow) -> PiSession:
    """Convert an SFT dataset row into Pi session entries."""
    now = datetime.now(UTC)
    timestamp = now.isoformat().replace("+00:00", "Z")
    timestamp_ms = int(now.timestamp() * 1000)

    all_messages = [*row["prompt"], *row["completion"]]
    tool_names_by_call_id = {
        tool_call["id"]: tool_call["function"]["name"]
        for message in all_messages
        if message["role"] == "assistant"
        for tool_call in (message.get("tool_calls") or [])
    }

    entries: PiSession = [
        {
            "type": "session",
            "version": 3,
            "id": str(uuid.uuid4()),
            "timestamp": timestamp,
            "cwd": "/workspace",
        }
    ]
    tools = row.get("tools", [])
    parent_id: str | None = None

    for message in all_messages:
        role = message["role"]
        content = message.get("content", "")
        if isinstance(content, list):
            text_parts = [block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"]
            text = "\n".join(text_parts)
        else:
            text = content if isinstance(content, str) else ""

        if role == "system":
            tools_added = [tool["function"] for tool in tools if "function" in tool]
            pi_message: dict[str, Any] = {
                "role": "system",
                "content": text,
                "toolsAdded": tools_added,
                "timestamp": timestamp_ms,
            }
        elif role == "user":
            pi_message = {
                "role": "user",
                "content": [{"type": "text", "text": text}],
                "timestamp": timestamp_ms,
            }
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            reasoning = message.get("reasoning_content")
            if reasoning:
                blocks.append({"type": "thinking", "thinking": reasoning, "thinkingSignature": "reasoning_content"})
            if text:
                blocks.append({"type": "text", "text": text})
            tool_calls = message.get("tool_calls") or []
            for tool_call in tool_calls:
                function = tool_call["function"]
                raw_arguments = function.get("arguments", {})
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
                blocks.append(
                    {"type": "toolCall", "id": tool_call["id"], "name": function["name"], "arguments": arguments}
                )
            stop_reason = "toolUse" if tool_calls else "stop"
            pi_message = {
                "role": "assistant",
                "content": blocks,
                "stopReason": stop_reason,
                "timestamp": timestamp_ms,
            }
        elif role == "tool":
            call_id = message["tool_call_id"]
            pi_message = {
                "role": "toolResult",
                "toolCallId": call_id,
                "toolName": tool_names_by_call_id.get(call_id, ""),
                "content": [{"type": "text", "text": text}],
                "isError": False,
                "timestamp": timestamp_ms,
            }
        else:
            raise ValueError(f"Unsupported chat message role: {role!r}")

        entry_id = uuid.uuid4().hex[:8]
        entries.append(
            {
                "type": "message",
                "id": entry_id,
                "parentId": parent_id,
                "timestamp": timestamp,
                "message": pi_message,
            }
        )
        parent_id = entry_id

    return entries


def from_pi_payload(payload: dict[str, Any]) -> SftRow:
    """Convert a rendered Pi provider payload into an SFT dataset row."""
    messages: list[ChatMessage] = []
    for raw_message in payload["messages"][:-1]:
        message = dict(raw_message)
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, list):
            text_parts = [block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"]
            message["content"] = "\n".join(text_parts)
        raw_tool_calls = message.get("tool_calls")
        if raw_tool_calls:
            parsed_calls = []
            for tool_call in raw_tool_calls:
                function = dict(tool_call["function"])
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
                parsed_calls.append({**tool_call, "function": function})
            message["tool_calls"] = parsed_calls
        messages.append(message)

    first_user_index = next((index for index, msg in enumerate(messages) if msg.get("role") == "user"), None)
    if first_user_index is None:
        raise ValueError("Rendered Pi payload contains no user message")

    split_index = first_user_index + 1
    row: SftRow = {"prompt": messages[:split_index], "completion": messages[split_index:]}
    tools = payload.get("tools")
    if tools:
        row["tools"] = tools
    return row
