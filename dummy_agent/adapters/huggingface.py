from __future__ import annotations

from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message


class HuggingFaceLLM(BaseLLM):
    provider = "huggingface"

    """Minimal HuggingFace text-generation adapter.

    This adapter does not implement native tool calls because HuggingFace models
    do not expose one universal schema. Use it for final-answer generation, or
    extend it with a JSON tool-call parser for your chosen model template.
    """

    def __init__(self, model: str, **client_kwargs: Any) -> None:
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise ImportError("Install with `pip install -e '.[huggingface]'` to use HuggingFaceLLM.") from exc
        self.model = model
        self.client = InferenceClient(model=model, **client_kwargs)

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        prompt = "\n".join(f"{message.role}: {message.content}" for message in messages)
        if tools:
            prompt += "\nAvailable tools are listed as JSON schemas, but native tool calling is not enabled here."
        text = self.client.text_generation(prompt, max_new_tokens=512)
        return LLMResponse(content=str(text))
