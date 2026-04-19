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
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[_message_to_openai(message) for message in messages],
            tools=list(tools or []),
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
