from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message, ToolCall


class OllamaLLM(BaseLLM):
    provider = "ollama"

    def __init__(
        self,
        model: str = "llama3.1:8b",
        *,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.2,
        num_ctx: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_message_to_ollama(message) for message in messages],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if self.num_ctx:
            payload["options"]["num_ctx"] = self.num_ctx
        if tools:
            payload["tools"] = list(tools)
            payload["format"] = "json"

        response = self._post_json("/api/chat", payload)
        message = response.get("message", {})
        return LLMResponse(
            content=str(message.get("content", "")),
            tool_calls=_tool_calls_from_message(message),
            usage=_usage_from_response(response),
            raw=response,
        )

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as handle:
                return json.loads(handle.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. "
                f"Start Ollama and pull the model with: ollama pull {self.model}"
            ) from exc


def _message_to_ollama(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.role == "tool" and message.name:
        payload["name"] = message.name
    if message.tool_calls:
        payload["tool_calls"] = [
            {"function": {"name": call.name, "arguments": call.arguments}}
            for call in message.tool_calls
        ]
    return payload


def _tool_calls_from_message(message: dict[str, Any]) -> list[ToolCall]:
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function", {}) if isinstance(call, dict) else {}
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"value": arguments}
        calls.append(
            ToolCall(
                id=str(call.get("id") or f"ollama_call_{index}"),
                name=str(function.get("name", "")),
                arguments=dict(arguments or {}),
            )
        )
    return calls


def _usage_from_response(response: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ]
    return {key: response[key] for key in keys if key in response}

