from __future__ import annotations

import sys
import types
from typing import Any

from dummy_agent.adapters.huggingface import HuggingFaceLLM
from dummy_agent.llm import Message


def test_huggingface_adapter_uses_chat_completion(monkeypatch) -> None:
    captured = _install_fake_hf(monkeypatch)

    llm = HuggingFaceLLM(model="meta-llama/test", provider="together", token="secret")
    response = llm.chat([Message(role="system", content="system"), Message(role="user", content="hello")])

    assert response.content == '{"goal": "ok"}'
    assert captured["init"]["provider"] == "together"
    assert captured["kwargs"]["model"] == "meta-llama/test"
    assert captured["kwargs"]["messages"][0]["role"] == "system"


def test_huggingface_adapter_supports_json_schema(monkeypatch) -> None:
    captured = _install_fake_hf(monkeypatch)

    llm = HuggingFaceLLM(model="meta-llama/test", provider="cerebras", token="secret")
    response = llm.chat_with_json_schema(
        [Message(role="user", content="plan")],
        {"type": "object", "properties": {"goal": {"type": "string"}}, "required": ["goal"]},
    )

    assert response.content == '{"goal": "ok"}'
    assert captured["kwargs"]["response_format"]["type"] == "json_schema"
    assert captured["kwargs"]["response_format"]["json_schema"]["strict"] is True
    assert captured["kwargs"]["response_format"]["json_schema"]["schema"]["required"] == ["goal"]


def _install_fake_hf(monkeypatch):
    fake_module = types.ModuleType("huggingface_hub")
    captured: dict[str, Any] = {}

    class FakeMessage:
        content = '{"goal": "ok"}'
        tool_calls = None

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]
        usage = {"prompt_tokens": 10, "completion_tokens": 5}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeInferenceClient:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = FakeChat()

    fake_module.InferenceClient = FakeInferenceClient
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)
    return captured

