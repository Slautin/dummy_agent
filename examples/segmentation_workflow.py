from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dummy_agent import BaseLLM, JsonlMemoryStore, LLMResponse, Message, ToolCall, UniversalAgent
from dummy_agent.prompts import PromptSections
from dummy_agent.tools import BaseTool, ToolRegistry, ToolResult


class SegmentTextTool(BaseTool):
    name = "segment_text"
    description = "Split text into coarse topical segments."
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "max_words": {"type": "integer", "default": 18},
        },
        "required": ["text"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        text = str(kwargs["text"])
        max_words = int(kwargs.get("max_words", 18))
        words = text.split()
        segments = [" ".join(words[index : index + max_words]) for index in range(0, len(words), max_words)]
        return ToolResult(content="\n".join(f"{idx + 1}. {segment}" for idx, segment in enumerate(segments)), data=segments)


class DemoSegmentationLLM(BaseLLM):
    """A deterministic fake LLM that demonstrates the agent loop."""

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            user_text = next(message.content for message in messages if message.role == "user")
            return LLMResponse(
                content="I will segment the text first.",
                tool_calls=[ToolCall(id="call_1", name="segment_text", arguments={"text": user_text, "max_words": 1})],
            )

        tool_output = next(message.content for message in reversed(messages) if message.role == "tool")
        return LLMResponse(content=f"Segmentation complete:\n{tool_output}")


def main() -> None:
    prompts = PromptSections(
        system="You are a universal workflow agent.",
        tool_policy="Use tools when they provide a more reliable intermediate result. Summarize tool output clearly.",
        domain="Segmentation means splitting source text into coherent, readable chunks without changing wording.",
    )
    tools = ToolRegistry([SegmentTextTool()])
    memory = JsonlMemoryStore(Path(__file__).resolve().parents[1] / ".agent_memory")
    memory.add_lesson("For segmentation tasks, use segment_text before producing the final answer.")
    agent = UniversalAgent(llm=DemoSegmentationLLM(), tools=tools, prompts=prompts, memory=memory)
    result = agent.run(
        "Universal agents need provider-agnostic interfaces, prompt boundaries, tools, "
        "and small workflows that prove the loop works before adding production complexity."
    )
    print(result.final)
    print(f"\nPerformance: {result.iterations} iterations, {len(result.tool_calls)} tool calls, {result.duration_ms} ms")


if __name__ == "__main__":
    main()
