from __future__ import annotations

import json
from typing import Any

from dummy_agent.adapters.ollama import OllamaLLM
from dummy_agent.llm import Message


def test_ollama_adapter_posts_chat_payload(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(
                {
                    "message": {"role": "assistant", "content": "{\"goal\": \"ok\"}"},
                    "prompt_eval_count": 12,
                    "eval_count": 5,
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    llm = OllamaLLM(model="llama-test", base_url="http://localhost:11434", num_ctx=8192)
    response = llm.chat([Message(role="user", content="hello")])

    assert response.content == '{"goal": "ok"}'
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["model"] == "llama-test"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["options"]["num_ctx"] == 8192
    assert response.usage["prompt_eval_count"] == 12

