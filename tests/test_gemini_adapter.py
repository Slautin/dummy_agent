from __future__ import annotations

import builtins
import sys
import types
from typing import Any

from dummy_agent.adapters.gemini import GeminiLLM
from dummy_agent.llm import Message


def test_gemini_adapter_returns_text(monkeypatch) -> None:
    captured = _install_fake_google_genai(monkeypatch)

    llm = GeminiLLM(model="gemini-test", api_key="secret")
    response = llm.chat([Message(role="system", content="system"), Message(role="user", content="hello")])

    assert response.content == '{"goal": "ok"}'
    assert captured["model"] == "gemini-test"
    assert captured["config"].kwargs["system_instruction"] == "system"


def test_gemini_adapter_supports_json_schema(monkeypatch) -> None:
    captured = _install_fake_google_genai(monkeypatch)

    llm = GeminiLLM(model="gemini-test", api_key="secret")
    response = llm.chat_with_json_schema(
        [Message(role="user", content="return json")],
        {"type": "object", "properties": {"goal": {"type": "string"}}, "required": ["goal"]},
    )

    assert response.content == '{"goal": "ok"}'
    assert captured["config"].kwargs["response_mime_type"] == "application/json"
    assert captured["config"].kwargs["response_json_schema"]["required"] == ["goal"]


def _install_fake_google_genai(monkeypatch):
    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_types = types.ModuleType("google.genai.types")
    captured: dict[str, Any] = {}

    class FakeResponse:
        text = '{"goal": "ok"}'
        function_calls = []
        usage_metadata = None

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.models = FakeModels()

    class FakeGenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeAutomaticFunctionCallingConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakePart:
        @staticmethod
        def from_text(text: str):
            return ("text", text)

    class FakeContent:
        def __init__(self, role: str, parts: list[Any]):
            self.role = role
            self.parts = parts

    fake_genai.Client = FakeClient
    fake_types.GenerateContentConfig = FakeGenerateContentConfig
    fake_types.AutomaticFunctionCallingConfig = FakeAutomaticFunctionCallingConfig
    fake_types.Part = FakePart
    fake_types.Content = FakeContent
    fake_google.genai = fake_genai
    fake_genai.types = fake_types
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setattr(builtins, "__import__", builtins.__import__)
    return captured
