from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message, ToolCall


class HuggingFaceLLM(BaseLLM):
    provider = "huggingface"

    def __init__(
        self,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
        *,
        provider: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        **client_kwargs: Any,
    ) -> None:
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise ImportError("Install with `pip install -e '.[huggingface]'` to use HuggingFaceLLM.") from exc
        self.model = model
        self.provider_name = provider
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = InferenceClient(model=model, provider=provider, **client_kwargs)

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
        json_schema = {
            "name": "SPMAnalysisPlan",
            "schema": dict(response_json_schema),
            "strict": True,
        }
        return self._chat_completion(
            messages=messages,
            response_format={"type": "json_schema", "json_schema": json_schema},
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
            "messages": [_message_to_hf(message) for message in messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = list(tools)
        if response_format:
            kwargs["response_format"] = dict(response_format)

        try:
            response = self.client.chat.completions.create(**kwargs)
        except (AttributeError, TypeError):
            response = self.client.chat_completion(**kwargs)
        message = response.choices[0].message
        return LLMResponse(
            content=str(getattr(message, "content", "") or ""),
            tool_calls=_extract_tool_calls(message),
            usage=_usage(response),
            raw=response,
        )


def _message_to_hf(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.name:
        payload["name"] = message.name
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id:
        payload["tool_call_id"] = message.tool_call_id
    return payload


def _extract_tool_calls(message: Any) -> list[ToolCall]:
    calls = getattr(message, "tool_calls", None) or []
    tool_calls: list[ToolCall] = []
    for index, call in enumerate(calls):
        function = getattr(call, "function", None)
        name = getattr(function, "name", "") if function is not None else ""
        arguments = getattr(function, "arguments", {}) if function is not None else {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"value": arguments}
        tool_calls.append(
            ToolCall(
                id=str(getattr(call, "id", None) or f"hf_call_{index}"),
                name=str(name),
                arguments=dict(arguments or {}),
            )
        )
    return tool_calls


def _usage(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return dict(usage.model_dump())
    if isinstance(usage, dict):
        return usage
    return {}
