from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dummy_agent import BaseLLM, JsonlMemoryStore, LLMResponse, Message, ToolCall, UniversalAgent
from dummy_agent.prompts import PromptSections
from dummy_agent.spm import SPMChannel, SPMImage
from dummy_agent.tools import (
    CompareSPMChannelsTool,
    ComputeSPMEdgesTool,
    FilterSPMImageTool,
    InspectSPMChannelsTool,
    MeasureSPMComponentsTool,
    MorphologySPMMaskTool,
    NormalizeSPMChannelTool,
    SegmentSPMRegionsTool,
    ToolRegistry,
)


class DemoSPMSegmentationLLM(BaseLLM):
    provider = "demo"
    model = "spm-segmentation-agent"

    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(tool_calls=[ToolCall(id="inspect", name="inspect_spm_channels", arguments={"spm_json": _user_payload(messages)})])
        if self.calls == 2:
            return LLMResponse(tool_calls=[ToolCall(id="norm", name="normalize_spm_channel", arguments={"spm_json": _user_payload(messages), "channel": "height"})])
        if self.calls == 3:
            return LLMResponse(tool_calls=[ToolCall(id="filter", name="filter_spm_image", arguments={"image_json": _last_tool(messages), "method": "median", "size": 3})])
        if self.calls == 4:
            return LLMResponse(tool_calls=[ToolCall(id="edges", name="compute_spm_edges", arguments={"image_json": _last_tool(messages), "method": "gradient_magnitude", "sigma": 0})])
        if self.calls == 5:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="mask",
                        name="segment_spm_regions",
                        arguments={"image_json": _last_tool(messages), "threshold_method": "percentile", "percentile": 70, "min_component_pixels": 2},
                    )
                ]
            )
        if self.calls == 6:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="morphology",
                        name="morphology_spm_mask",
                        arguments={"mask_json": _last_tool(messages), "operation": "close", "radius": 1},
                    )
                ]
            )
        if self.calls == 7:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="measure",
                        name="measure_spm_components",
                        arguments={"spm_json": _user_payload(messages), "mask_json": _last_tool(messages), "measure_channels": ["Height", "Amplitude"]},
                    )
                ]
            )
        measured = _last_tool(messages)
        return LLMResponse(
            content=(
                "SPM segmentation workflow complete. The tool chain inspected channels, normalized Height, "
                "filtered it, computed gradient edges, segmented candidates, refined the mask with morphology, "
                "and measured components. "
                f"Measured component payload:\n{measured}"
            )
        )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    spm = _synthetic_multichannel_spm()
    tools = ToolRegistry(
        [
            InspectSPMChannelsTool(),
            NormalizeSPMChannelTool(),
            FilterSPMImageTool(),
            ComputeSPMEdgesTool(),
            SegmentSPMRegionsTool(),
            MorphologySPMMaskTool(),
            MeasureSPMComponentsTool(),
            CompareSPMChannelsTool(),
        ]
    )
    agent = UniversalAgent(
        llm=DemoSPMSegmentationLLM(),
        tools=tools,
        prompts=PromptSections(
            system="You are an SPM segmentation agent.",
            tool_policy="Inspect channels first. Use numerical tools before making claims. Preserve channel provenance.",
            domain=(
                "For grain-boundary candidates, prioritize topography/height edges. "
                "For domain-wall candidates, prefer phase or PFM channels when present and use amplitude as supporting evidence."
            ),
        ),
        memory=JsonlMemoryStore(project_root / ".agent_memory" / "spm_segmentation_agent"),
        max_tool_iterations=9,
    )
    result = agent.run(spm.to_json())
    print(result.final)
    print(f"\nPerformance: {result.iterations} iterations, {len(result.tool_calls)} tool calls, {result.duration_ms} ms")


def _synthetic_multichannel_spm() -> SPMImage:
    height = SPMChannel(
        name="Height",
        data=[
            [0, 0, 0, 6, 6, 6],
            [0, 0, 0, 6, 6, 6],
            [0, 0, 0, 6, 6, 6],
            [1, 1, 1, 7, 7, 7],
        ],
        units="nm",
        quantity="height",
        title="Height",
    )
    amplitude = SPMChannel(
        name="Amplitude",
        data=[
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
        ],
        units="V",
        quantity="amplitude",
        title="Amplitude",
    )
    return SPMImage.from_channels(source="synthetic", channels={"Height": height, "Amplitude": amplitude}, primary_channel="Height")


def _user_payload(messages: Sequence[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def _last_tool(messages: Sequence[Message]) -> str:
    return next(message.content for message in reversed(messages) if message.role == "tool")


if __name__ == "__main__":
    main()
