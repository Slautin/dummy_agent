from __future__ import annotations

from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message, ToolCall


class AnthropicLLM(BaseLLM):
    provider = "anthropic"

    def __init__(self, model: str = "claude-3-5-sonnet-latest", max_tokens: int = 1024, **client_kwargs: Any) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError("Install with `pip install -e '.[anthropic]'` to use AnthropicLLM.") from exc
        self.model = model
        self.max_tokens = max_tokens
        self.client = Anthropic(**client_kwargs)

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        system = "\n\n".join(message.content for message in messages if message.role == "system")
        chat_messages = [_message_to_anthropic(message) for message in messages if message.role != "system"]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system or None,
            messages=chat_messages,
            tools=[_tool_to_anthropic(tool) for tool in tools or []],
        )

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                content_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        usage = response.usage.model_dump() if getattr(response, "usage", None) else {}
        return LLMResponse(content="\n".join(content_parts), tool_calls=tool_calls, usage=usage, raw=response)


def _message_to_anthropic(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}],
        }
    if message.tool_calls:
        content: list[dict[str, Any]] = []
        if message.content:
            content.append({"type": "text", "text": message.content})
        content.extend(
            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
            for call in message.tool_calls
        )
        return {"role": message.role, "content": content}
    return {"role": message.role, "content": message.content}


def _tool_to_anthropic(tool: Mapping[str, Any]) -> dict[str, Any]:
    function = tool["function"]
    return {
        "name": function["name"],
        "description": function.get("description", ""),
        "input_schema": function.get("parameters", {"type": "object", "properties": {}}),
    }
