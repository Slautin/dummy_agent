from __future__ import annotations

import sys
import types
from typing import Any

from dummy_agent.adapters.openai import OpenAILLM
from dummy_agent.llm import Message


def test_openai_adapter_uses_chat_completion(monkeypatch) -> None:
    captured = _install_fake_openai(monkeypatch)

    llm = OpenAILLM(model="gpt-test", api_key="secret")
    response = llm.chat([Message(role="system", content="system"), Message(role="user", content="hello")])

    assert response.content == '{"goal": "ok"}'
    assert captured["kwargs"]["model"] == "gpt-test"
    assert captured["kwargs"]["messages"][0]["role"] == "system"
    assert "response_format" not in captured["kwargs"]


def test_openai_adapter_supports_json_schema(monkeypatch) -> None:
    captured = _install_fake_openai(monkeypatch)

    llm = OpenAILLM(model="gpt-test", api_key="secret")
    response = llm.chat_with_json_schema(
        [Message(role="user", content="plan")],
        {"type": "object", "properties": {"goal": {"type": "string"}}, "required": ["goal"]},
    )

    assert response.content == '{"goal": "ok"}'
    response_format = captured["kwargs"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "SPMAnalysisPlan"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["required"] == ["goal"]
    assert schema["additionalProperties"] is False


def test_openai_adapter_strict_schema_expands_tool_arguments(monkeypatch) -> None:
    captured = _install_fake_openai(monkeypatch)

    llm = OpenAILLM(model="gpt-test", api_key="secret")
    llm.chat_with_json_schema(
        [Message(role="user", content="plan")],
        {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool_name": {"type": "string"},
                            "arguments": {"type": "object"},
                            "reason": {"type": "string"},
                        },
                        "required": ["tool_name", "arguments", "reason"],
                    },
                }
            },
            "required": ["steps"],
        },
    )

    step_schema = captured["kwargs"]["response_format"]["json_schema"]["schema"]["properties"]["steps"]["items"]
    args_schema = step_schema["properties"]["arguments"]
    assert step_schema["additionalProperties"] is False
    assert args_schema["additionalProperties"] is False
    assert "method" in args_schema["properties"]
    assert "channels" in args_schema["properties"]


def _install_fake_openai(monkeypatch):
    fake_module = types.ModuleType("openai")
    captured: dict[str, Any] = {}

    class FakeUsage:
        def model_dump(self):
            return {"prompt_tokens": 10, "completion_tokens": 5}

    class FakeMessage:
        content = '{"goal": "ok"}'
        tool_calls = None

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]
        usage = FakeUsage()

    class FakeCompletions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = FakeChat()

    fake_module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    return captured
