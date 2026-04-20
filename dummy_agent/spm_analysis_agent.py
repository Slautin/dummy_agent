from __future__ import annotations

import json
from typing import Any

from dummy_agent.llm import BaseLLM, Message
from dummy_agent.spm_analysis_memory import SPMAnalysisMemory
from dummy_agent.spm_analysis_models import SPMAnalysisPlan, SPMAnalysisRequest, SPMAnalysisResult, SPMAnalysisStep, SPMPlanTrace
from dummy_agent.spm_analysis_workflow import SPMWorkflowExecutor


class SPMAnalysisAgent:
    """Agentic SPM image-analysis orchestrator.

    The default planner is deterministic and prompt-aware, so notebooks and
    tests work without API keys. Passing an LLM lets the same class ask a model
    to rewrite the plan while keeping execution and memory unchanged.
    """

    def __init__(
        self,
        *,
        executor: SPMWorkflowExecutor,
        memory: SPMAnalysisMemory | None = None,
        llm: BaseLLM | None = None,
        max_refinement_rounds: int = 1,
        allow_fallback_planner: bool = True,
        allow_execution_fallback: bool = True,
        allow_repair_to_heuristic: bool = True,
    ) -> None:
        self.executor = executor
        self.memory = memory
        self.llm = llm
        self.max_refinement_rounds = max_refinement_rounds
        self.allow_fallback_planner = allow_fallback_planner
        self.allow_execution_fallback = allow_execution_fallback
        self.allow_repair_to_heuristic = allow_repair_to_heuristic
        self._last_plan_error: str | None = None
        self._last_llm_response: str | None = None

    async def analyze(self, request: SPMAnalysisRequest) -> SPMAnalysisResult:
        if self.memory and request.user_feedback:
            self.memory.record_feedback(query=request.query, feedback=request.user_feedback, session_id=request.session_id)

        trace = await self.draft_plan(request)
        return await self.execute_plan(request, trace)

    async def draft_plan(self, request: SPMAnalysisRequest) -> SPMPlanTrace:
        remembered = self.memory.recall(request.query) if self.memory else []
        session_history = self.memory.recall_session(request.session_id) if self.memory else []
        channel_summary = await self.executor.inspect(request.spm_image_json)
        available_tools = await self.executor.available_tools()
        return self.plan(
            request=request,
            channel_summary=channel_summary,
            memory=remembered,
            available_tools=available_tools,
            session_history=session_history,
        )

    async def execute_plan(self, request: SPMAnalysisRequest, trace: SPMPlanTrace | SPMAnalysisPlan) -> SPMAnalysisResult:
        if isinstance(trace, SPMAnalysisPlan):
            trace = SPMPlanTrace(plan=trace, source="manual", channel_summary={})
        plan = trace.plan
        try:
            execution = await self.executor.execute(plan, request.spm_image_json)
        except Exception as exc:
            if trace.source not in {"llm", "llm_repaired"} or not self.allow_execution_fallback:
                raise
            plan = _heuristic_plan(request=request, channel_summary=trace.channel_summary, memory=plan.memory_used)
            plan = _with_fallback_note(plan, exc)
            execution = await self.executor.execute(plan, request.spm_image_json)
        result = self._build_result(request, plan, execution.artifacts, execution.metrics)

        for _ in range(self.max_refinement_rounds):
            refinement = self._suggest_refinement(result)
            if refinement is None:
                break
            refined_plan = _append_refinement(plan, refinement)
            execution = await self.executor.execute(refined_plan, request.spm_image_json)
            result = self._build_result(request, refined_plan, execution.artifacts, execution.metrics)
            plan = refined_plan

        if self.memory:
            self.memory.record_result(request, result)
        return result

    def plan(
        self,
        *,
        request: SPMAnalysisRequest,
        channel_summary: dict[str, Any],
        memory: list[str] | None = None,
        available_tools: list[dict[str, Any]] | None = None,
        session_history: list[dict[str, Any]] | None = None,
    ) -> SPMPlanTrace:
        memory = memory or []
        available_tools = available_tools or []
        session_history = session_history or []
        if self.llm is not None:
            llm_trace = self._plan_with_llm(
                request=request,
                channel_summary=channel_summary,
                memory=memory,
                available_tools=available_tools,
                session_history=session_history,
            )
            if llm_trace is not None:
                return llm_trace
        if not self.allow_fallback_planner:
            detail = self._last_plan_error or "LLM planner did not return a valid plan and fallback planner is disabled."
            if self._last_llm_response:
                detail = f"{detail}\nRaw LLM response preview:\n{self._last_llm_response[:2000]}"
            raise RuntimeError(detail)
        return SPMPlanTrace(
            plan=_heuristic_plan(request=request, channel_summary=channel_summary, memory=memory),
            source="heuristic",
            channel_summary=_compact_channel_summary(channel_summary),
            available_tools=_compact_tools(available_tools),
            session_history=session_history,
            fallback_reason=self._last_plan_error or "No LLM configured.",
        )

    def learn_from_feedback(
        self,
        *,
        query: str,
        feedback: str,
        result: SPMAnalysisResult | None = None,
        session_id: str | None = None,
    ) -> None:
        if not self.memory:
            return
        resolved_session_id = session_id or (result.session_id if result else None)
        self.memory.record_feedback(
            query=query,
            feedback=feedback,
            plan=result.plan if result else None,
            metrics=result.metrics if result else None,
            session_id=resolved_session_id,
        )
        if resolved_session_id and result:
            request = SPMAnalysisRequest(
                spm_image_json="",
                query=query,
                user_feedback=feedback,
                session_id=resolved_session_id,
            )
            self.memory.record_attempt(session_id=resolved_session_id, request=request, result=result, feedback=feedback)

    def _plan_with_llm(
        self,
        *,
        request: SPMAnalysisRequest,
        channel_summary: dict[str, Any],
        memory: list[str],
        available_tools: list[dict[str, Any]],
        session_history: list[dict[str, Any]],
    ) -> SPMPlanTrace | None:
        prompt = _planner_prompt(
            request=request,
            channel_summary=channel_summary,
            memory=memory,
            available_tools=available_tools,
            session_history=session_history,
        )
        messages = [Message(role="system", content=SPM_PLANNER_SYSTEM), Message(role="user", content=prompt)]
        if hasattr(self.llm, "chat_with_json_schema"):
            response = self.llm.chat_with_json_schema(messages, SPM_PLAN_RESPONSE_SCHEMA)
        else:
            response = self.llm.chat(messages)
        self._last_llm_response = response.content
        try:
            payload = _load_json_object(response.content)
            raw_plan = _plan_from_payload(payload, request=request, channel_summary=channel_summary, memory=memory)
            repaired_plan = _repair_llm_plan(
                raw_plan,
                request=request,
                channel_summary=channel_summary,
                allow_repair_to_heuristic=self.allow_repair_to_heuristic,
            )
            repaired = repaired_plan != raw_plan
            return SPMPlanTrace(
                plan=repaired_plan,
                source="llm_repaired" if repaired else "llm",
                channel_summary=_compact_channel_summary(channel_summary),
                available_tools=_compact_tools(available_tools),
                session_history=session_history,
                raw_llm_response=response.content,
                raw_plan=raw_plan,
                repaired=repaired,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._last_plan_error = str(exc)
            return None

    def _build_result(
        self,
        request: SPMAnalysisRequest,
        plan: SPMAnalysisPlan,
        artifacts: dict[str, str],
        metrics: dict[str, Any],
    ) -> SPMAnalysisResult:
        comparison = json.loads(artifacts.get("comparison_json", "{}"))
        return SPMAnalysisResult(
            session_id=request.session_id,
            query=request.query,
            plan=plan,
            mask_json=artifacts.get("mask_json"),
            components_json=artifacts.get("components_json"),
            comparison=comparison,
            metrics=metrics,
            interpretation=_interpret_result(request.query, plan, metrics, comparison),
            uncertainty=_uncertainty(metrics),
            artifacts=artifacts,
        )

    def _suggest_refinement(self, result: SPMAnalysisResult) -> SPMAnalysisStep | None:
        mask_fraction = float(result.metrics.get("mask_fraction", 0.0) or 0.0)
        if mask_fraction <= 0.0005:
            return SPMAnalysisStep(
                tool_name="segment_spm_regions",
                arguments={
                    "image_json": "$last_image_json",
                    "threshold_method": "percentile",
                    "percentile": 88.0,
                    "min_component_pixels": 3,
                },
                reason="The first mask was almost empty, so lower the threshold once.",
            )
        if mask_fraction >= 0.35:
            return SPMAnalysisStep(
                tool_name="morphology_spm_mask",
                arguments={"mask_json": "$last_mask_json", "operation": "remove_small_objects", "min_component_pixels": 25},
                reason="The first mask covered a large fraction of the image, so remove small noisy objects once.",
            )
        return None


SPM_PLANNER_SYSTEM = """You are an SPM image analysis planner. Return only JSON for SPMAnalysisPlan, with no markdown.
Use only tools listed in available_tools. Do not invent tools or algorithms.
Use placeholders '$spm_json', '$last_image_json', and '$last_mask_json' for dataflow.
Every step must include tool_name, arguments, and reason.
For each tool, define all planner_required_arguments shown in available_tools.
Use session_history to avoid repeating unsuccessful channel, tool, and parameter combinations.
Change only a small number of parameters per iteration unless the user asks for a different strategy.
Do not include dataflow_arguments_filled_by_executor unless you intentionally want to show the placeholder."""

ALLOWED_TOOLS = {
    "normalize_spm_channel",
    "filter_spm_image",
    "compute_spm_edges",
    "segment_spm_regions",
    "morphology_spm_mask",
    "measure_spm_components",
    "compare_spm_channels",
}
FILTER_METHODS = {"median", "mean", "gaussian", "line_median_subtract", "line_mean_subtract", "plane_subtract"}
EDGE_METHODS = {"gradient_magnitude", "sobel", "scharr", "laplace", "canny_simple", "canny_skimage"}
THRESHOLD_METHODS = {"percentile", "mean_std", "otsu"}
MORPHOLOGY_OPERATIONS = {"dilate", "erode", "open", "close", "fill_holes", "remove_small_objects", "skeletonize_simple"}

SPM_PLAN_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goal": {
            "type": "string",
            "description": "The user's SPM analysis goal, copied or briefly restated.",
        },
        "selected_channel": {
            "type": "string",
            "description": "The primary SPM channel to analyze.",
        },
        "supporting_channels": {
            "type": "array",
            "description": "Other channel names to use for validation or comparison.",
            "items": {"type": "string"},
        },
        "steps": {
            "type": "array",
            "description": "Ordered executable tool calls.",
            "items": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "enum": [
                            "normalize_spm_channel",
                            "filter_spm_image",
                            "compute_spm_edges",
                            "segment_spm_regions",
                            "morphology_spm_mask",
                            "measure_spm_components",
                            "compare_spm_channels",
                        ],
                    },
                    "arguments": {
                        "type": "object",
                        "description": "Tool arguments. Include all planner-required arguments for the selected tool, such as channel, method, threshold_method, percentile, operation, and channels. Dataflow placeholders may be omitted because the executor can fill them.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why this step is useful for the requested SPM analysis.",
                    },
                },
                "required": ["tool_name", "arguments", "reason"],
            },
        },
        "rationale": {
            "type": "string",
            "description": "Brief justification for the full workflow.",
        },
    },
    "required": ["goal", "selected_channel", "supporting_channels", "steps", "rationale"],
}


def _heuristic_plan(
    *,
    request: SPMAnalysisRequest,
    channel_summary: dict[str, Any],
    memory: list[str],
) -> SPMAnalysisPlan:
    query = request.query.lower()
    channels = [channel["name"] for channel in channel_summary.get("channels", [])]
    selected = _select_channel(query, channel_summary)
    supporting = [channel for channel in channels if channel != selected][:3]
    feedback_text = " ".join(memory + ([request.user_feedback] if request.user_feedback else [])).lower()

    task = _task_kind(query)
    filter_method = "line_median_subtract" if any(word in feedback_text for word in ("line", "stripe", "scan")) else "gaussian"
    edge_method = "canny_simple" if task == "domain_wall" else "scharr" if task == "grain_boundary" else "gradient_magnitude"
    percentile = 92.0 if task == "domain_wall" else 88.0 if task == "grain_boundary" else 90.0
    min_pixels = 5 if task == "domain_wall" else 15

    if any(word in feedback_text for word in ("noisy", "noise", "false", "too many")):
        percentile = min(98.0, percentile + 3.0)
        min_pixels += 10
    if any(word in feedback_text for word in ("miss", "missing", "weak", "too few")):
        percentile = max(75.0, percentile - 5.0)
        min_pixels = max(2, min_pixels - 3)

    steps = [
        SPMAnalysisStep(
            tool_name="normalize_spm_channel",
            arguments={"spm_json": "$spm_json", "channel": selected, "method": "robust_percentile"},
            reason="Normalize the selected physical channel before comparing gradients.",
        ),
        SPMAnalysisStep(
            tool_name="filter_spm_image",
            arguments={"image_json": "$last_image_json", "method": filter_method, "sigma": 1.0, "size": 3},
            reason="Suppress scan noise and local pixel noise before edge detection.",
        ),
        SPMAnalysisStep(
            tool_name="compute_spm_edges",
            arguments={"image_json": "$last_image_json", "method": edge_method, "sigma": 1.0},
            reason="Convert the processed channel into a candidate boundary-strength image.",
        ),
        SPMAnalysisStep(
            tool_name="segment_spm_regions",
            arguments={
                "image_json": "$last_image_json",
                "threshold_method": "percentile",
                "percentile": percentile,
                "min_component_pixels": min_pixels,
            },
            reason="Threshold high edge response into candidate boundary pixels.",
        ),
    ]

    if task == "domain_wall":
        steps.append(
            SPMAnalysisStep(
                tool_name="morphology_spm_mask",
                arguments={"mask_json": "$last_mask_json", "operation": "skeletonize_simple", "radius": 1},
                reason="Domain walls are expected to be thin, so keep pixel-level wall traces.",
            )
        )
    else:
        steps.append(
            SPMAnalysisStep(
                tool_name="morphology_spm_mask",
                arguments={"mask_json": "$last_mask_json", "operation": "close", "radius": 1},
                reason="Boundary-like regions should be locally continuous.",
            )
        )

    measure_channels = [selected] + supporting
    steps.extend(
        [
            SPMAnalysisStep(
                tool_name="measure_spm_components",
                arguments={"spm_json": "$spm_json", "mask_json": "$last_mask_json", "measure_channels": measure_channels},
                reason="Measure candidate regions and preserve per-channel evidence.",
            ),
            SPMAnalysisStep(
                tool_name="compare_spm_channels",
                arguments={"spm_json": "$spm_json", "mask_json": "$last_mask_json", "channels": measure_channels},
                reason="Compare inside/outside mask signal across available supporting channels.",
            ),
        ]
    )

    return SPMAnalysisPlan(
        goal=request.query,
        selected_channel=selected,
        supporting_channels=supporting,
        steps=steps,
        rationale=(
            f"Planned a {task.replace('_', ' ')} workflow from the query, channel names, "
            "and recalled user feedback. The plan remains simple: normalize, filter, edge, segment, refine, measure."
        ),
        memory_used=memory,
    )


def _plan_from_payload(
    payload: dict[str, Any],
    *,
    request: SPMAnalysisRequest,
    channel_summary: dict[str, Any],
    memory: list[str],
) -> SPMAnalysisPlan:
    payload = _unwrap_plan_payload(payload)
    steps_payload = _extract_steps_payload(payload)
    if not steps_payload:
        raise ValueError(f"LLM plan JSON has no steps. Top-level keys: {sorted(payload)}")

    selected_channel = str(payload.get("selected_channel") or payload.get("channel") or payload.get("primary_channel") or "")
    if not selected_channel:
        selected_channel = _select_channel(request.query.lower(), channel_summary)

    supporting_channels = payload.get("supporting_channels") or payload.get("support_channels") or payload.get("channels") or []
    if isinstance(supporting_channels, str):
        supporting_channels = [supporting_channels]

    return SPMAnalysisPlan(
        goal=str(payload.get("goal") or payload.get("task") or payload.get("query") or request.query),
        selected_channel=selected_channel,
        supporting_channels=[str(channel) for channel in supporting_channels],
        steps=[_step_from_payload(step) for step in steps_payload],
        rationale=str(payload.get("rationale") or payload.get("reason") or payload.get("explanation") or "LLM-generated SPM analysis plan."),
        memory_used=memory,
    )


def _unwrap_plan_payload(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("plan", "analysis_plan", "workflow", "spm_analysis_plan"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return payload


def _extract_steps_payload(payload: dict[str, Any]) -> list[Any]:
    for key in ("steps", "workflow", "tool_calls", "tools", "operations"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    plan = payload.get("plan")
    if isinstance(plan, list):
        return plan
    return []


def _step_from_payload(step: Any) -> SPMAnalysisStep:
    if not isinstance(step, dict):
        raise TypeError(f"Plan step must be an object, got {type(step).__name__}")
    tool_name = step.get("tool_name") or step.get("tool") or step.get("name") or step.get("function")
    if not tool_name:
        raise ValueError(f"Plan step is missing tool_name/tool/name: {step}")
    arguments = step.get("arguments") or step.get("args") or step.get("parameters") or step.get("input") or {}
    if not isinstance(arguments, dict):
        raise TypeError(f"Plan step arguments must be an object for {tool_name}.")
    reason = step.get("reason") or step.get("rationale") or step.get("description") or ""
    return SPMAnalysisStep(tool_name=str(tool_name), arguments=dict(arguments), reason=str(reason))


def _select_channel(query: str, channel_summary: dict[str, Any]) -> str:
    channels = channel_summary.get("channels", [])
    names = [str(channel.get("name", "")) for channel in channels]
    lowered = {name.lower(): name for name in names}
    for name in names:
        if name.lower() in query:
            return name

    preferences = []
    if "domain" in query or "wall" in query:
        preferences = ["phase", "pfm", "amplitude", "height", "topography"]
    elif "grain" in query or "boundary" in query:
        preferences = ["height", "topography", "amplitude", "phase"]
    else:
        preferences = ["height", "topography", "phase", "amplitude"]

    for preference in preferences:
        for lowered_name, original in lowered.items():
            if preference in lowered_name:
                return original
    return str(channel_summary.get("primary_channel") or names[0])


def _task_kind(query: str) -> str:
    if "domain" in query or "wall" in query:
        return "domain_wall"
    if "grain" in query or "boundary" in query:
        return "grain_boundary"
    return "generic_boundary"


def _interpret_result(query: str, plan: SPMAnalysisPlan, metrics: dict[str, Any], comparison: dict[str, Any]) -> str:
    mask_fraction = metrics.get("mask_fraction")
    component_count = metrics.get("component_count")
    comparisons = comparison.get("comparisons", []) if isinstance(comparison, dict) else []
    support = ""
    if comparisons:
        strongest = max(comparisons, key=lambda item: abs(float(item.get("effect_size", 0.0))))
        support = (
            f" Strongest inside/outside contrast is in {strongest.get('channel')} "
            f"(effect_size={float(strongest.get('effect_size', 0.0)):.3g})."
        )
    return (
        f"Executed an agent-selected workflow for '{query}' on channel {plan.selected_channel}. "
        f"The mask fraction is {float(mask_fraction or 0.0):.3%} with {component_count} measured components."
        f"{support}"
    )


def _uncertainty(metrics: dict[str, Any]) -> str:
    mask_fraction = float(metrics.get("mask_fraction", 0.0) or 0.0)
    if mask_fraction == 0.0:
        return "No candidate pixels were retained; the threshold may be too strict or the selected channel may be wrong."
    if mask_fraction > 0.35:
        return "The mask covers a large image fraction; this may include texture or noise rather than only boundaries."
    return "Prototype segmentation result; physical interpretation should be checked against raw channels and user feedback."


def _append_refinement(plan: SPMAnalysisPlan, refinement: SPMAnalysisStep) -> SPMAnalysisPlan:
    steps = list(plan.steps)
    for index, step in enumerate(steps):
        if step.tool_name == refinement.tool_name:
            steps[index] = refinement
            break
    else:
        steps.append(refinement)
    return SPMAnalysisPlan(
        goal=plan.goal,
        selected_channel=plan.selected_channel,
        supporting_channels=plan.supporting_channels,
        steps=steps,
        rationale=plan.rationale + " One automatic refinement was applied after inspecting mask metrics.",
        memory_used=plan.memory_used,
    )


def _repair_llm_plan(
    plan: SPMAnalysisPlan,
    *,
    request: SPMAnalysisRequest,
    channel_summary: dict[str, Any],
    allow_repair_to_heuristic: bool,
) -> SPMAnalysisPlan:
    selected = _select_valid_channel(plan.selected_channel, request, channel_summary)
    supporting = _valid_supporting_channels(plan.supporting_channels, selected, channel_summary)
    measure_channels = [selected] + supporting
    repaired_steps: list[SPMAnalysisStep] = []

    for step in plan.steps:
        if step.tool_name not in ALLOWED_TOOLS:
            continue
        arguments = dict(step.arguments)
        if step.tool_name == "normalize_spm_channel":
            arguments["spm_json"] = "$spm_json"
            arguments["channel"] = _select_valid_channel(str(arguments.get("channel", selected)), request, channel_summary)
            arguments["method"] = _choice(str(arguments.get("method", "robust_percentile")), {"robust_percentile", "minmax", "zscore", "zero_center", "absolute"}, "robust_percentile")
        elif step.tool_name == "filter_spm_image":
            arguments["image_json"] = "$last_image_json"
            arguments["method"] = _choice(str(arguments.get("method", "gaussian")), FILTER_METHODS, "gaussian")
            arguments["size"] = int(arguments.get("size", 3) or 3)
            arguments["sigma"] = float(arguments.get("sigma", 1.0) or 1.0)
        elif step.tool_name == "compute_spm_edges":
            arguments["image_json"] = "$last_image_json"
            method = str(arguments.get("method", "gradient_magnitude"))
            arguments["method"] = "canny_simple" if method == "canny" else _choice(method, EDGE_METHODS, "gradient_magnitude")
            arguments["sigma"] = float(arguments.get("sigma", 1.0) or 1.0)
        elif step.tool_name == "segment_spm_regions":
            arguments["image_json"] = "$last_image_json"
            arguments["threshold_method"] = _choice(str(arguments.get("threshold_method", "percentile")), THRESHOLD_METHODS, "percentile")
            arguments["percentile"] = float(arguments.get("percentile", 92.0) or 92.0)
            arguments["min_component_pixels"] = int(arguments.get("min_component_pixels", 5) or 5)
        elif step.tool_name == "morphology_spm_mask":
            arguments["mask_json"] = "$last_mask_json"
            arguments["operation"] = _choice(str(arguments.get("operation", "skeletonize_simple")), MORPHOLOGY_OPERATIONS, "skeletonize_simple")
            arguments["radius"] = int(arguments.get("radius", 1) or 1)
        elif step.tool_name == "measure_spm_components":
            arguments["spm_json"] = "$spm_json"
            arguments["mask_json"] = "$last_mask_json"
            arguments["measure_channels"] = _valid_measure_channels(arguments.get("measure_channels"), measure_channels, channel_summary)
        elif step.tool_name == "compare_spm_channels":
            arguments["spm_json"] = "$spm_json"
            arguments["mask_json"] = "$last_mask_json"
            arguments["channels"] = _valid_measure_channels(arguments.get("channels"), measure_channels, channel_summary)

        repaired_steps.append(SPMAnalysisStep(tool_name=step.tool_name, arguments=arguments, reason=step.reason))

    if not _has_minimum_dataflow(repaired_steps):
        if not allow_repair_to_heuristic:
            names = [step.tool_name for step in repaired_steps]
            raise ValueError(
                "LLM plan is not executable after repair and heuristic replacement is disabled. "
                "The plan must include at least normalize_spm_channel, segment_spm_regions, "
                f"and measure_spm_components. Repaired tool order was: {names}"
            )
        return _heuristic_plan(request=request, channel_summary=channel_summary, memory=plan.memory_used)
    return SPMAnalysisPlan(
        goal=plan.goal,
        selected_channel=selected,
        supporting_channels=supporting,
        steps=repaired_steps,
        rationale=plan.rationale + " Plan arguments were normalized against the local tool contract.",
        memory_used=plan.memory_used,
    )


def _has_minimum_dataflow(steps: list[SPMAnalysisStep]) -> bool:
    names = [step.tool_name for step in steps]
    return (
        "normalize_spm_channel" in names
        and "segment_spm_regions" in names
        and "measure_spm_components" in names
    )


def _select_valid_channel(candidate: str, request: SPMAnalysisRequest, channel_summary: dict[str, Any]) -> str:
    channels = [str(channel.get("name", "")) for channel in channel_summary.get("channels", [])]
    for channel in channels:
        if candidate.lower() == channel.lower():
            return channel
    return _select_channel(request.query.lower(), channel_summary)


def _valid_supporting_channels(candidates: list[str], selected: str, channel_summary: dict[str, Any]) -> list[str]:
    available = [str(channel.get("name", "")) for channel in channel_summary.get("channels", [])]
    result = []
    for candidate in candidates:
        for channel in available:
            if candidate.lower() == channel.lower() and channel != selected and channel not in result:
                result.append(channel)
    if result:
        return result[:3]
    return [channel for channel in available if channel != selected][:3]


def _valid_measure_channels(value: Any, fallback: list[str], channel_summary: dict[str, Any]) -> list[str]:
    available = [str(channel.get("name", "")) for channel in channel_summary.get("channels", [])]
    candidates = value if isinstance(value, list) else fallback
    result = []
    for candidate in candidates:
        for channel in available:
            if str(candidate).lower() == channel.lower() and channel not in result:
                result.append(channel)
    return result or fallback


def _choice(value: str, allowed: set[str], fallback: str) -> str:
    return value if value in allowed else fallback


def _with_fallback_note(plan: SPMAnalysisPlan, error: Exception) -> SPMAnalysisPlan:
    return SPMAnalysisPlan(
        goal=plan.goal,
        selected_channel=plan.selected_channel,
        supporting_channels=plan.supporting_channels,
        steps=plan.steps,
        rationale=f"{plan.rationale} LLM plan execution failed, so deterministic fallback was used: {error}",
        memory_used=plan.memory_used,
    )


def _planner_prompt(
    *,
    request: SPMAnalysisRequest,
    channel_summary: dict[str, Any],
    memory: list[str],
    available_tools: list[dict[str, Any]],
    session_history: list[dict[str, Any]],
) -> str:
    return json.dumps(
        {
            "request": _request_summary(request),
            "channel_summary": _compact_channel_summary(channel_summary),
            "available_tools": _compact_tools(available_tools),
            "memory": _compact_memory(memory),
            "session_history": _compact_session_history(session_history),
            "iteration_policy": {
                "use_session_history": bool(session_history),
                "avoid_exact_repetition": True,
                "prefer_targeted_changes": True,
                "feedback_is_more_important_than_generic_memory": True,
            },
            "data_contract": {
                "full_image_data_available_to_executor": True,
                "planner_receives_pixel_arrays": False,
                "dataflow_placeholders": ["$spm_json", "$last_image_json", "$last_mask_json"],
            },
            "required_json_keys": [
                "goal",
                "selected_channel",
                "supporting_channels",
                "steps",
                "rationale",
            ],
        },
        ensure_ascii=True,
    )


def _compact_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact = []
    for tool in tools:
        name = str(tool.get("name", ""))
        if name == "inspect_spm_channels":
            continue
        compact.append(
            {
                "name": name,
                "description": str(tool.get("description", ""))[:500],
                "input_schema": _compact_schema(tool.get("input_schema", {})),
                "planner_contract": _planner_tool_contract(name),
            }
        )
    return compact


def _planner_tool_contract(name: str) -> dict[str, Any]:
    contracts: dict[str, dict[str, Any]] = {
        "normalize_spm_channel": {
            "dataflow_arguments_filled_by_executor": {"spm_json": "$spm_json"},
            "planner_required_arguments": ["channel", "method"],
            "choices": {
                "method": ["robust_percentile", "minmax", "zscore", "zero_center", "absolute"],
            },
            "recommended_defaults": {"method": "robust_percentile"},
        },
        "filter_spm_image": {
            "dataflow_arguments_filled_by_executor": {"image_json": "$last_image_json"},
            "planner_required_arguments": ["method"],
            "choices": {
                "method": ["median", "mean", "gaussian", "line_median_subtract", "line_mean_subtract", "plane_subtract"],
            },
            "recommended_defaults": {"method": "gaussian", "sigma": 1.0, "size": 3},
        },
        "compute_spm_edges": {
            "dataflow_arguments_filled_by_executor": {"image_json": "$last_image_json"},
            "planner_required_arguments": ["method"],
            "choices": {
                "method": ["gradient_magnitude", "sobel", "scharr", "laplace", "canny_simple", "canny_skimage"],
            },
            "recommended_defaults": {"method": "canny_simple", "sigma": 1.0},
        },
        "segment_spm_regions": {
            "dataflow_arguments_filled_by_executor": {"image_json": "$last_image_json"},
            "planner_required_arguments": ["threshold_method"],
            "choices": {
                "threshold_method": ["percentile", "mean_std", "otsu"],
            },
            "recommended_defaults": {"threshold_method": "percentile", "percentile": 92.0, "min_component_pixels": 5},
        },
        "morphology_spm_mask": {
            "dataflow_arguments_filled_by_executor": {"mask_json": "$last_mask_json"},
            "planner_required_arguments": ["operation"],
            "choices": {
                "operation": ["dilate", "erode", "open", "close", "fill_holes", "remove_small_objects", "skeletonize_simple"],
            },
            "recommended_defaults": {"operation": "skeletonize_simple", "radius": 1},
        },
        "measure_spm_components": {
            "dataflow_arguments_filled_by_executor": {"spm_json": "$spm_json", "mask_json": "$last_mask_json"},
            "planner_required_arguments": ["measure_channels"],
            "recommended_defaults": {"measure_channels": "selected_channel + supporting_channels"},
        },
        "compare_spm_channels": {
            "dataflow_arguments_filled_by_executor": {"spm_json": "$spm_json", "mask_json": "$last_mask_json"},
            "planner_required_arguments": ["channels"],
            "recommended_defaults": {"channels": "selected_channel + supporting_channels"},
        },
    }
    return contracts.get(name, {})


def _compact_schema(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    result: dict[str, Any] = {}
    for key in ("type", "required", "properties"):
        if key not in schema:
            continue
        if key != "properties":
            result[key] = schema[key]
            continue
        properties = {}
        for prop_name, prop_schema in list((schema.get("properties") or {}).items())[:20]:
            if isinstance(prop_schema, dict):
                properties[prop_name] = {
                    k: prop_schema[k]
                    for k in ("type", "description", "enum", "default")
                    if k in prop_schema
                }
            else:
                properties[prop_name] = prop_schema
        result["properties"] = properties
    return result


def _request_summary(request: SPMAnalysisRequest) -> dict[str, Any]:
    return {
        "query": request.query,
        "session_id": request.session_id,
        "context": _compact_mapping(request.context),
        "user_feedback": request.user_feedback,
    }


def _compact_channel_summary(channel_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": channel_summary.get("source"),
        "primary_channel": channel_summary.get("primary_channel"),
        "channel_count": channel_summary.get("channel_count"),
        "channels": [_compact_channel(channel) for channel in channel_summary.get("channels", [])],
        "metadata_keys": sorted((channel_summary.get("metadata") or {}).keys()),
        "original_metadata_keys": list(channel_summary.get("original_metadata_keys", []))[:50],
    }


def _compact_channel(channel: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": channel.get("name"),
        "shape": channel.get("shape"),
        "units": channel.get("units"),
        "quantity": channel.get("quantity"),
        "title": channel.get("title"),
        "data_type": channel.get("data_type"),
        "min": _round_number(channel.get("min")),
        "max": _round_number(channel.get("max")),
        "mean": _round_number(channel.get("mean")),
        "std": _round_number(channel.get("std")),
        "metadata_keys": list(channel.get("metadata_keys", []))[:30],
        "original_metadata_keys": list(channel.get("original_metadata_keys", []))[:30],
    }


def _compact_memory(memory: list[str]) -> list[str]:
    return [item[:1000] for item in memory[:5]]


def _compact_session_history(session_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return session_history[-5:]


def _compact_mapping(values: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            compact[str(key)] = value
        elif isinstance(value, list):
            compact[str(key)] = [str(item)[:200] for item in value[:20]]
        elif isinstance(value, dict):
            compact[str(key)] = {str(inner_key): str(inner_value)[:200] for inner_key, inner_value in list(value.items())[:20]}
        else:
            compact[str(key)] = str(value)[:200]
    return compact


def _round_number(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    return value


def _load_json_object(text: str) -> dict[str, Any]:
    text = _strip_markdown_fence(text.strip())
    decoder = json.JSONDecoder()
    try:
        payload, _ = decoder.raw_decode(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise
        payload, _ = decoder.raw_decode(text[start:])
    if not isinstance(payload, dict):
        raise TypeError("Planner response JSON must be an object.")
    return payload


def _strip_markdown_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()
