from __future__ import annotations

from pathlib import Path
import asyncio
from typing import Any, Mapping, Sequence

from dummy_agent.llm import BaseLLM, LLMResponse, Message
from dummy_agent.spm import SPMChannel, SPMImage
from dummy_agent.spm_analysis_agent import SPMAnalysisAgent
from dummy_agent.spm_analysis_agent import _load_json_object
from dummy_agent.spm_analysis_memory import SPMAnalysisMemory
from dummy_agent.spm_analysis_models import SPMAnalysisRequest
from dummy_agent.spm_analysis_workflow import DirectSPMProcessingClient, SPMWorkflowExecutor


def test_spm_analysis_agent_plans_and_executes_domain_wall_workflow(tmp_path: Path) -> None:
    asyncio.run(_run_domain_wall_workflow(tmp_path))


async def _run_domain_wall_workflow(tmp_path: Path) -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        memory=SPMAnalysisMemory(tmp_path),
        max_refinement_rounds=0,
    )

    result = await agent.analyze(
        SPMAnalysisRequest(
            spm_image_json=_synthetic_spm().to_json(),
            query="Find domain walls and use amplitude as support.",
            context={"sample": "synthetic"},
        )
    )

    assert result.plan.selected_channel == "Amplitude"
    assert result.mask_json is not None
    assert result.components_json is not None
    assert result.metrics["tool_count"] == len(result.plan.steps)
    assert "mask_fraction" in result.metrics
    assert "agent-selected workflow" in result.interpretation


def test_spm_analysis_agent_uses_feedback_memory(tmp_path: Path) -> None:
    asyncio.run(_run_feedback_memory(tmp_path))


async def _run_feedback_memory(tmp_path: Path) -> None:
    memory = SPMAnalysisMemory(tmp_path)
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        memory=memory,
        max_refinement_rounds=0,
    )

    first = await agent.analyze(
        SPMAnalysisRequest(
            spm_image_json=_synthetic_spm().to_json(),
            query="Find grain boundaries.",
            user_feedback="The previous mask was too noisy with scan line artifacts.",
        )
    )
    second = await agent.analyze(SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find grain boundaries."))

    assert "line_median_subtract" in str([step.arguments for step in second.plan.steps])
    assert first.plan.selected_channel == "Height"
    assert memory.recall("grain boundaries scan line")


def test_session_history_reaches_next_llm_plan(tmp_path: Path) -> None:
    asyncio.run(_run_session_history_check(tmp_path))


async def _run_session_history_check(tmp_path: Path) -> None:
    memory = SPMAnalysisMemory(tmp_path)
    llm = CapturingPlannerLLM()
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        memory=memory,
        llm=llm,
        max_refinement_rounds=0,
    )
    request = SPMAnalysisRequest(
        spm_image_json=_synthetic_spm().to_json(),
        query="Find domain walls.",
        session_id="synthetic-domain-wall-session",
    )

    first_trace = await agent.draft_plan(request)
    first_result = await agent.execute_plan(request, first_trace)
    agent.learn_from_feedback(
        query=request.query,
        feedback="Some small domains are missing; lower the threshold and validate against amplitude.",
        result=first_result,
    )

    await agent.draft_plan(request)

    assert memory.recall_session("synthetic-domain-wall-session")
    assert "session_history" in llm.last_user_prompt
    assert "Some small domains are missing" in llm.last_user_prompt
    assert "lower threshold percentile" in llm.last_user_prompt


def test_llm_planner_prompt_does_not_include_full_spm_json() -> None:
    asyncio.run(_run_llm_planner_prompt_size_check())


async def _run_llm_planner_prompt_size_check() -> None:
    llm = CapturingPlannerLLM()
    spm = _synthetic_spm()
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=llm,
        max_refinement_rounds=0,
    )

    result = await agent.analyze(
        SPMAnalysisRequest(
            spm_image_json=spm.to_json(),
            query="Find domain walls.",
            context={"operator_note": "use all channels but do not expose full arrays to planner"},
        )
    )

    prompt = llm.last_user_prompt
    assert result.plan.selected_channel == "Amplitude"
    assert '"spm_image_json"' not in prompt
    assert '"image"' not in prompt
    assert '"data"' not in prompt
    assert "planner_receives_pixel_arrays" in prompt
    assert "planner_required_arguments" in prompt
    assert "dataflow_arguments_filled_by_executor" in prompt
    assert "canny_simple" in prompt
    assert len(prompt) < 6000


def test_llm_plan_is_repaired_before_execution() -> None:
    asyncio.run(_run_llm_plan_repair_check())


async def _run_llm_plan_repair_check() -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=BadPlannerLLM(),
        max_refinement_rounds=0,
    )

    result = await agent.analyze(SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls."))

    filter_step = next(step for step in result.plan.steps if step.tool_name == "filter_spm_image")
    assert filter_step.arguments["image_json"] == "$last_image_json"
    assert filter_step.arguments["method"] == "gaussian"
    assert result.mask_json is not None


def test_agent_can_draft_plan_before_execution() -> None:
    asyncio.run(_run_draft_plan_check())


async def _run_draft_plan_check() -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=BadPlannerLLM(),
        max_refinement_rounds=0,
    )
    request = SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls.")

    trace = await agent.draft_plan(request)

    assert trace.raw_llm_response is not None
    assert trace.raw_plan is not None
    assert trace.repaired is True
    assert trace.source == "llm_repaired"
    assert trace.plan.steps[1].arguments["method"] == "gaussian"

    result = await agent.execute_plan(request, trace)

    assert result.plan == trace.plan
    assert result.mask_json is not None


def test_planner_json_parser_accepts_extra_text_after_first_object() -> None:
    payload = _load_json_object('{"goal": "ok"}\n{"extra": "ignored"}')

    assert payload == {"goal": "ok"}


def test_llm_plan_accepts_gemini_workflow_shape() -> None:
    asyncio.run(_run_gemini_workflow_shape_check())


async def _run_gemini_workflow_shape_check() -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=GeminiShapePlannerLLM(),
        allow_fallback_planner=False,
        allow_execution_fallback=False,
        max_refinement_rounds=0,
    )
    request = SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls.")

    trace = await agent.draft_plan(request)

    assert trace.raw_plan is not None
    assert trace.raw_plan.goal == "Find domain walls."
    assert trace.raw_plan.steps[0].tool_name == "normalize_spm_channel"
    assert trace.source in {"llm", "llm_repaired"}


class CapturingPlannerLLM(BaseLLM):
    provider = "test"
    model = "capturing-planner"

    def __init__(self) -> None:
        self.last_user_prompt = ""

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        self.last_user_prompt = next(message.content for message in messages if message.role == "user")
        return LLMResponse(
            content=(
                "{"
                '"goal": "Find domain walls.",'
                '"selected_channel": "Amplitude",'
                '"supporting_channels": ["Height"],'
                '"steps": ['
                '{"tool_name": "normalize_spm_channel", "arguments": {"spm_json": "$spm_json", "channel": "Amplitude", "method": "robust_percentile"}, "reason": "Normalize amplitude."},'
                '{"tool_name": "filter_spm_image", "arguments": {"image_json": "$last_image_json", "method": "gaussian", "sigma": 1.0}, "reason": "Denoise."},'
                '{"tool_name": "compute_spm_edges", "arguments": {"image_json": "$last_image_json", "method": "canny_simple", "sigma": 1.0}, "reason": "Find thin boundaries."},'
                '{"tool_name": "segment_spm_regions", "arguments": {"image_json": "$last_image_json", "threshold_method": "percentile", "percentile": 90, "min_component_pixels": 2}, "reason": "Segment boundaries."},'
                '{"tool_name": "morphology_spm_mask", "arguments": {"mask_json": "$last_mask_json", "operation": "skeletonize_simple"}, "reason": "Thin walls."},'
                '{"tool_name": "measure_spm_components", "arguments": {"spm_json": "$spm_json", "mask_json": "$last_mask_json", "measure_channels": ["Amplitude", "Height"]}, "reason": "Measure."},'
                '{"tool_name": "compare_spm_channels", "arguments": {"spm_json": "$spm_json", "mask_json": "$last_mask_json", "channels": ["Amplitude", "Height"]}, "reason": "Compare."}'
                '],'
                '"rationale": "Use compact summary only."'
                "}"
            )
        )


class BadPlannerLLM(BaseLLM):
    provider = "test"
    model = "bad-planner"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                "{"
                '"goal": "Find domain walls.",'
                '"selected_channel": "Amplitude",'
                '"supporting_channels": ["Height"],'
                '"steps": ['
                '{"tool_name": "normalize_spm_channel", "arguments": {"spm_json": "$spm_json", "channel": "Amplitude"}, "reason": "Normalize."},'
                '{"tool_name": "filter_spm_image", "arguments": {"image_json": "$spm_json", "method": "bilateral"}, "reason": "Bad but plausible LLM choice."},'
                '{"tool_name": "compute_spm_edges", "arguments": {"image_json": "$last_image_json", "method": "canny"}, "reason": "Alias should be repaired."},'
                '{"tool_name": "segment_spm_regions", "arguments": {"image_json": "$last_image_json", "threshold_method": "percentile"}, "reason": "Segment."},'
                '{"tool_name": "morphology_spm_mask", "arguments": {"mask_json": "$last_mask_json", "operation": "skeletonize"}, "reason": "Unsupported alias."},'
                '{"tool_name": "measure_spm_components", "arguments": {"spm_json": "$spm_json", "mask_json": "$last_mask_json", "measure_channels": ["Amplitude", "Height"]}, "reason": "Measure."}'
                '],'
                '"rationale": "This plan needs repair."'
                "}"
            )
        )


class GeminiShapePlannerLLM(BaseLLM):
    provider = "test"
    model = "gemini-shape"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                "{"
                '"workflow": ['
                '{"tool": "normalize_spm_channel", "args": {"channel": "Amplitude"}, "description": "Normalize likely wall contrast channel."},'
                '{"tool": "filter_spm_image", "args": {"method": "gaussian"}, "description": "Denoise."},'
                '{"tool": "compute_spm_edges", "args": {"method": "canny_simple"}, "description": "Find edges."},'
                '{"tool": "segment_spm_regions", "args": {"threshold_method": "percentile", "percentile": 92}, "description": "Segment wall pixels."},'
                '{"tool": "morphology_spm_mask", "args": {"operation": "skeletonize_simple"}, "description": "Thin walls."},'
                '{"tool": "measure_spm_components", "args": {"measure_channels": ["Amplitude", "Height"]}, "description": "Measure components."}'
                '],'
                '"selected_channel": "Amplitude",'
                '"rationale": "Gemini-style schema without goal."'
                "}"
            )
        )


def test_spm_planner_uses_structured_output_when_available() -> None:
    asyncio.run(_run_structured_planner_check())


async def _run_structured_planner_check() -> None:
    llm = StructuredPlannerLLM()
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=llm,
        allow_fallback_planner=False,
        allow_execution_fallback=False,
        max_refinement_rounds=0,
    )

    trace = await agent.draft_plan(SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls."))

    assert llm.schema is not None
    assert llm.schema["required"] == ["goal", "selected_channel", "supporting_channels", "steps", "rationale"]
    assert trace.source in {"llm", "llm_repaired"}


def test_openai_strict_nullable_arguments_are_cleaned_before_execution() -> None:
    asyncio.run(_run_strict_nullable_arguments_check())


async def _run_strict_nullable_arguments_check() -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=StrictNullablePlannerLLM(),
        allow_fallback_planner=False,
        allow_execution_fallback=False,
        max_refinement_rounds=0,
    )
    request = SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls.")

    trace = await agent.draft_plan(request)
    result = await agent.execute_plan(request, trace)

    assert result.mask_json is not None
    segment_step = next(step for step in result.plan.steps if step.tool_name == "segment_spm_regions")
    assert "std_factor" in segment_step.arguments
    assert segment_step.arguments["std_factor"] is None


def test_repair_preserves_llm_plan_without_filter_when_heuristic_repair_disabled() -> None:
    asyncio.run(_run_preserve_no_filter_plan_check())


async def _run_preserve_no_filter_plan_check() -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=NoFilterPlannerLLM(),
        allow_fallback_planner=False,
        allow_execution_fallback=False,
        allow_repair_to_heuristic=False,
        max_refinement_rounds=0,
    )

    trace = await agent.draft_plan(SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls."))

    tool_names = [step.tool_name for step in trace.plan.steps]
    assert tool_names == ["normalize_spm_channel", "compute_spm_edges", "segment_spm_regions", "measure_spm_components"]
    assert trace.source == "llm_repaired"


def test_repair_to_heuristic_can_be_disabled_for_incomplete_llm_plan() -> None:
    asyncio.run(_run_disabled_heuristic_repair_check())


async def _run_disabled_heuristic_repair_check() -> None:
    agent = SPMAnalysisAgent(
        executor=SPMWorkflowExecutor(DirectSPMProcessingClient()),
        llm=IncompletePlannerLLM(),
        allow_fallback_planner=False,
        allow_execution_fallback=False,
        allow_repair_to_heuristic=False,
        max_refinement_rounds=0,
    )

    try:
        await agent.draft_plan(SPMAnalysisRequest(spm_image_json=_synthetic_spm().to_json(), query="Find domain walls."))
    except RuntimeError as exc:
        assert "heuristic replacement is disabled" in str(exc)
    else:
        raise AssertionError("Expected incomplete LLM plan to fail instead of using heuristic repair.")


class StructuredPlannerLLM(CapturingPlannerLLM):
    def __init__(self) -> None:
        super().__init__()
        self.schema: Mapping[str, Any] | None = None

    def chat_with_json_schema(
        self,
        messages: Sequence[Message],
        response_json_schema: Mapping[str, Any],
    ) -> LLMResponse:
        self.schema = response_json_schema
        return self.chat(messages)


class NoFilterPlannerLLM(BaseLLM):
    provider = "test"
    model = "no-filter-planner"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                "{"
                '"goal": "Find domain walls.",'
                '"selected_channel": "Amplitude",'
                '"supporting_channels": ["Height"],'
                '"steps": ['
                '{"tool_name": "normalize_spm_channel", "arguments": {"channel": "Amplitude", "method": "robust_percentile"}, "reason": "Normalize."},'
                '{"tool_name": "compute_spm_edges", "arguments": {"method": "canny_simple"}, "reason": "Edges."},'
                '{"tool_name": "segment_spm_regions", "arguments": {"threshold_method": "percentile", "percentile": 90}, "reason": "Segment."},'
                '{"tool_name": "measure_spm_components", "arguments": {"measure_channels": ["Amplitude", "Height"]}, "reason": "Measure."}'
                '],'
                '"rationale": "Use direct edge segmentation without filtering."'
                "}"
            )
        )


class StrictNullablePlannerLLM(BaseLLM):
    provider = "test"
    model = "strict-nullable-planner"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        null_arguments = (
            '"channel": null,'
            '"method": null,'
            '"lower_percentile": null,'
            '"upper_percentile": null,'
            '"size": null,'
            '"sigma": null,'
            '"low_threshold": null,'
            '"high_threshold": null,'
            '"threshold_method": null,'
            '"percentile": null,'
            '"std_factor": null,'
            '"min_component_pixels": null,'
            '"operation": null,'
            '"radius": null,'
            '"measure_channels": null,'
            '"channels": null'
        )
        return LLMResponse(
            content=(
                "{"
                '"goal": "Find domain walls.",'
                '"selected_channel": "Amplitude",'
                '"supporting_channels": ["Height"],'
                '"steps": ['
                '{"tool_name": "normalize_spm_channel", "arguments": {' + null_arguments + '}, "reason": "Normalize."},'
                '{"tool_name": "compute_spm_edges", "arguments": {' + null_arguments + '}, "reason": "Edges."},'
                '{"tool_name": "segment_spm_regions", "arguments": {' + null_arguments + '}, "reason": "Segment."},'
                '{"tool_name": "measure_spm_components", "arguments": {' + null_arguments + '}, "reason": "Measure."}'
                '],'
                '"rationale": "Mimic OpenAI strict schema with nullable unused fields."'
                "}"
            )
        )


class IncompletePlannerLLM(BaseLLM):
    provider = "test"
    model = "incomplete-planner"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                "{"
                '"goal": "Find domain walls.",'
                '"selected_channel": "Amplitude",'
                '"supporting_channels": ["Height"],'
                '"steps": ['
                '{"tool_name": "normalize_spm_channel", "arguments": {"channel": "Amplitude", "method": "robust_percentile"}, "reason": "Normalize only."}'
                '],'
                '"rationale": "Incomplete plan."'
                "}"
            )
        )


def _synthetic_spm() -> SPMImage:
    height = SPMChannel(
        name="Height",
        data=[
            [0, 0, 0, 5, 5, 5],
            [0, 0, 0, 5, 5, 5],
            [0, 0, 0, 5, 5, 5],
            [1, 1, 1, 6, 6, 6],
        ],
        units="nm",
        quantity="height",
        title="Height",
    )
    amplitude = SPMChannel(
        name="Amplitude",
        data=[
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
        ],
        units="V",
        quantity="amplitude",
        title="Amplitude",
    )
    return SPMImage.from_channels(source="synthetic", channels={"Height": height, "Amplitude": amplitude}, primary_channel="Height")
