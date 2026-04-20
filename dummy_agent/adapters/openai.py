from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message, ToolCall


class OpenAILLM(BaseLLM):
    provider = "openai"

    def __init__(self, model: str = "gpt-4.1-mini", **client_kwargs: Any) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install with `pip install -e '.[openai]'` to use OpenAILLM.") from exc
        self.model = model
        self.client = OpenAI(**client_kwargs)

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        return self._chat_completion(messages=messages, tools=tools)

    def chat_with_json_schema(
        self,
        messages: Sequence[Message],
        response_json_schema: Mapping[str, Any],
    ) -> LLMResponse:
        return self._chat_completion(
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "SPMAnalysisPlan",
                    "schema": _to_openai_strict_schema(dict(response_json_schema)),
                    "strict": True,
                },
            },
        )

    def _chat_completion(
        self,
        *,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_format: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [_message_to_openai(message) for message in messages],
        }
        if tools:
            kwargs["tools"] = list(tools)
        if response_format:
            kwargs["response_format"] = dict(response_format)
        response = self.client.chat.completions.create(
            **kwargs,
        )
        choice = response.choices[0].message
        tool_calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=json.loads(call.function.arguments or "{}"),
            )
            for call in choice.tool_calls or []
        ]
        usage = response.usage.model_dump() if response.usage else {}
        return LLMResponse(content=choice.content or "", tool_calls=tool_calls, usage=usage, raw=response)


def _message_to_openai(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.name:
        payload["name"] = message.name
    if message.tool_call_id:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in message.tool_calls
        ]
    return payload


def _to_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert a practical JSON schema into OpenAI strict structured-output form."""

    return _strict_schema_node(schema, property_name=None)


def _strict_schema_node(node: Any, property_name: str | None) -> Any:
    if isinstance(node, list):
        return [_strict_schema_node(item, property_name=None) for item in node]
    if not isinstance(node, dict):
        return node

    node = dict(node)
    if node.get("type") == "object":
        if property_name == "arguments" and not node.get("properties"):
            node["properties"] = _openai_arguments_properties()
            node["required"] = list(node["properties"])
        else:
            properties = {
                key: _strict_schema_node(value, property_name=key)
                for key, value in dict(node.get("properties", {})).items()
            }
            node["properties"] = properties
            node["required"] = list(properties)
        node["additionalProperties"] = False
    elif node.get("type") == "array" and "items" in node:
        node["items"] = _strict_schema_node(node["items"], property_name=None)
    return node


def _openai_arguments_properties() -> dict[str, Any]:
    nullable_string = {"type": ["string", "null"]}
    nullable_number = {"type": ["number", "null"]}
    nullable_integer = {"type": ["integer", "null"]}
    nullable_string_array = {"type": ["array", "null"], "items": {"type": "string"}}
    return {
        "channel": nullable_string,
        "method": nullable_string,
        "lower_percentile": nullable_number,
        "upper_percentile": nullable_number,
        "size": nullable_integer,
        "sigma": nullable_number,
        "low_threshold": nullable_number,
        "high_threshold": nullable_number,
        "threshold_method": nullable_string,
        "percentile": nullable_number,
        "std_factor": nullable_number,
        "min_component_pixels": nullable_integer,
        "operation": nullable_string,
        "radius": nullable_integer,
        "measure_channels": nullable_string_array,
        "channels": nullable_string_array,
    }


