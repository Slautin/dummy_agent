from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message, ToolCall


class GeminiLLM(BaseLLM):
    provider = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        **client_kwargs: Any,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError("Install with `pip install -e '.[gemini]'` to use GeminiLLM.") from exc
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.client = genai.Client(**client_kwargs)

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        return self._generate(messages=messages, tools=tools)

    def chat_with_json_schema(
        self,
        messages: Sequence[Message],
        response_json_schema: Mapping[str, Any],
    ) -> LLMResponse:
        return self._generate(messages=messages, response_json_schema=response_json_schema)

    def _generate(
        self,
        *,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
        response_json_schema: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        try:
            from google.genai import types
        except ImportError as exc:
            raise ImportError("Install with `pip install -e '.[gemini]'` to use GeminiLLM.") from exc

        system_instruction = "\n\n".join(message.content for message in messages if message.role == "system") or None
        contents = _messages_to_contents(messages)
        config_kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if tools:
            config_kwargs["tools"] = [_tool_to_gemini(tool) for tool in tools]
            config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if response_json_schema:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = dict(response_json_schema)

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=_generate_content_config(types, config_kwargs),
        )
        tool_calls = _extract_tool_calls(response)
        usage = _usage_metadata(response)
        return LLMResponse(content=getattr(response, "text", "") or "", tool_calls=tool_calls, usage=usage, raw=response)


def _messages_to_contents(messages: Sequence[Message]) -> list[Any]:
    try:
        from google.genai import types
    except ImportError as exc:
        raise ImportError("Install with `pip install -e '.[gemini]'` to use GeminiLLM.") from exc

    contents: list[Any] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.role == "tool":
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=message.name or "tool",
                            response={"content": message.content, "tool_call_id": message.tool_call_id},
                        )
                    ],
                )
            )
            continue

        role = "model" if message.role == "assistant" else "user"
        parts = []
        if message.content:
            parts.append(types.Part.from_text(text=message.content))
        for call in message.tool_calls:
            parts.append(types.Part.from_function_call(name=call.name, args=call.arguments))
        if parts:
            contents.append(types.Content(role=role, parts=parts))
    return contents


def _tool_to_gemini(tool: Mapping[str, Any]) -> Any:
    try:
        from google.genai import types
    except ImportError as exc:
        raise ImportError("Install with `pip install -e '.[gemini]'` to use GeminiLLM.") from exc

    function = tool["function"]
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=function["name"],
                description=function.get("description", ""),
                parameters=function.get("parameters", {"type": "object", "properties": {}}),
            )
        ]
    )


def _extract_tool_calls(response: Any) -> list[ToolCall]:
    calls = getattr(response, "function_calls", None) or []
    tool_calls: list[ToolCall] = []
    for index, call in enumerate(calls):
        args = getattr(call, "args", {}) or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"value": args}
        tool_calls.append(
            ToolCall(
                id=getattr(call, "id", None) or f"gemini_call_{index}",
                name=str(getattr(call, "name", "")),
                arguments=dict(args),
            )
        )
    return tool_calls


def _usage_metadata(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return dict(usage.model_dump())
    if hasattr(usage, "to_json_dict"):
        return dict(usage.to_json_dict())
    return {}


def _generate_content_config(types: Any, config_kwargs: dict[str, Any]) -> Any:
    try:
        return types.GenerateContentConfig(**config_kwargs)
    except TypeError:
        if "response_json_schema" not in config_kwargs:
            raise
        fallback_kwargs = dict(config_kwargs)
        fallback_kwargs["response_schema"] = fallback_kwargs.pop("response_json_schema")
        return types.GenerateContentConfig(**fallback_kwargs)
