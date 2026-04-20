from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dummy_agent import BaseLLM, JsonlMemoryStore, LLMResponse, Message, ToolCall, UniversalAgent
from dummy_agent.prompts import PromptSections
from dummy_agent.tools import SPMAnalysisTool, SPMImportTool, ToolRegistry


class ImporterLLM(BaseLLM):
    provider = "demo"
    model = "spm-importer"

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            path = next(message.content for message in messages if message.role == "user").strip()
            return LLMResponse(
                content="I will import the SPM image.",
                tool_calls=[ToolCall(id="import_1", name="import_spm_image", arguments={"path": path, "channel": "height"})],
            )
        imported = next(message.content for message in reversed(messages) if message.role == "tool")
        return LLMResponse(content=imported)


class AnalystLLM(BaseLLM):
    provider = "demo"
    model = "spm-analyst"

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            image_json = next(message.content for message in messages if message.role == "user")
            return LLMResponse(
                content="I will segment high-gradient SPM boundaries.",
                tool_calls=[
                    ToolCall(
                        id="analysis_1",
                        name="analyze_spm_image",
                        arguments={"image_json": image_json, "gradient_sigma": 0.8, "min_component_pixels": 2},
                    )
                ],
            )
        analysis = next(message.content for message in reversed(messages) if message.role == "tool")
        return LLMResponse(content=f"Two-agent SPM workflow complete:\n{analysis}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    sample_path = project_root / ".agent_memory" / "sample_spm.csv"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    _write_sample_spm(sample_path)

    importer = UniversalAgent(
        llm=ImporterLLM(),
        tools=ToolRegistry([SPMImportTool()]),
        prompts=PromptSections(
            system="You are an SPM import agent.",
            tool_policy="Import microscope data and preserve metadata. Do not analyze morphology.",
            domain="SPM images are numeric grids, commonly height, phase, amplitude, or piezoresponse channels.",
        ),
        memory=JsonlMemoryStore(project_root / ".agent_memory" / "spm_importer"),
    )
    analyst = UniversalAgent(
        llm=AnalystLLM(),
        tools=ToolRegistry([SPMAnalysisTool()]),
        prompts=PromptSections(
            system="You are an SPM image analysis agent.",
            tool_policy="Use segmentation tools before giving boundary conclusions.",
            domain="Domain walls and grain boundaries often appear as high-gradient connected structures.",
        ),
        memory=JsonlMemoryStore(project_root / ".agent_memory" / "spm_analyst"),
    )

    imported = importer.run(str(sample_path))
    analysis = analyst.run(imported.final)
    print(analysis.final)
    print(
        "\nPerformance: "
        f"importer={imported.duration_ms} ms, analyst={analysis.duration_ms} ms, "
        f"tool_calls={len(imported.tool_calls) + len(analysis.tool_calls)}"
    )


def _write_sample_spm(path: Path) -> None:
    image = [
        [0, 0, 0, 0, 8, 8, 8, 8],
        [0, 0, 0, 0, 8, 8, 8, 8],
        [0, 0, 0, 0, 8, 8, 8, 8],
        [0, 0, 0, 0, 8, 8, 8, 8],
        [2, 2, 2, 2, 9, 9, 9, 9],
        [2, 2, 2, 2, 9, 9, 9, 9],
        [2, 2, 2, 2, 9, 9, 9, 9],
        [2, 2, 2, 2, 9, 9, 9, 9],
    ]
    path.write_text("\n".join(",".join(str(value) for value in row) for row in image), encoding="utf-8")


if __name__ == "__main__":
    main()
