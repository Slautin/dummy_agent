from __future__ import annotations

from typing import Any, Mapping, Sequence

from dummy_agent import BaseLLM, LLMResponse, Message, ToolCall, UniversalAgent
from dummy_agent.config import load_env_file
from dummy_agent.memory import JsonlMemoryStore
from dummy_agent.redaction import redact
from dummy_agent.tools import BaseTool, ToolRegistry, ToolResult


class EchoTool(BaseTool):
    name = "echo"
    description = "Echo text."
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        return ToolResult(content=str(kwargs["text"]))


class ToolCallingLLM(BaseLLM):
    provider = "test"

    def __init__(self) -> None:
        self.calls = 0
        self.model = "fake-tool-model"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(tool_calls=[ToolCall(id="1", name="echo", arguments={"text": "ok"})])
        return LLMResponse(content=next(message.content for message in messages if message.role == "tool"), usage={"tokens": 3})


def test_agent_executes_tool_loop() -> None:
    agent = UniversalAgent(ToolCallingLLM(), tools=ToolRegistry([EchoTool()]))

    result = agent.run("hello")

    assert result.final == "ok"


def test_agent_records_memory(tmp_path) -> None:
    memory = JsonlMemoryStore(tmp_path)
    agent = UniversalAgent(ToolCallingLLM(), tools=ToolRegistry([EchoTool()]), memory=memory)

    result = agent.run("hello")
    recalled = memory.recall("hello echo")

    assert result.ok is True
    assert result.tool_calls[0].name == "echo"
    assert result.llm_calls[0].provider == "test"
    assert result.llm_calls[0].model == "fake-tool-model"
    assert result.llm_calls[-1].usage == {"tokens": 3}
    assert recalled


def test_redacts_sensitive_data() -> None:
    value = redact(
        {
            "api_key": "sk-secretsecretsecretsecret",
            "nested": {"authorization": "Bearer abc"},
            "safe": "hello",
        }
    )

    assert value["api_key"] == "[REDACTED]"
    assert value["nested"]["authorization"] == "[REDACTED]"
    assert value["safe"] == "hello"


def test_load_env_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_LLM_PROVIDER", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text('AGENT_LLM_PROVIDER="anthropic"\n', encoding="utf-8")

    load_env_file(env_path)

    assert __import__("os").environ["AGENT_LLM_PROVIDER"] == "anthropic"
