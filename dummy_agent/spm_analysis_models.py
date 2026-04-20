from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SPMAnalysisRequest:
    spm_image_json: str
    query: str
    context: dict[str, Any] = field(default_factory=dict)
    user_feedback: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class SPMAnalysisStep:
    tool_name: str
    arguments: dict[str, Any]
    reason: str


@dataclass(frozen=True)
class SPMAnalysisPlan:
    goal: str
    selected_channel: str
    supporting_channels: list[str]
    steps: list[SPMAnalysisStep]
    rationale: str
    memory_used: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)


@dataclass(frozen=True)
class SPMPlanTrace:
    plan: SPMAnalysisPlan
    source: str
    channel_summary: dict[str, Any]
    available_tools: list[dict[str, Any]] = field(default_factory=list)
    session_history: list[dict[str, Any]] = field(default_factory=list)
    raw_llm_response: str | None = None
    raw_plan: SPMAnalysisPlan | None = None
    repaired: bool = False
    fallback_reason: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)


@dataclass(frozen=True)
class SPMAnalysisResult:
    session_id: str | None
    query: str
    plan: SPMAnalysisPlan
    mask_json: str | None
    components_json: str | None
    comparison: dict[str, Any]
    metrics: dict[str, Any]
    interpretation: str
    uncertainty: str
    artifacts: dict[str, str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True)


@dataclass(frozen=True)
class SPMWorkflowExecution:
    artifacts: dict[str, str]
    tool_outputs: list[dict[str, Any]]
    metrics: dict[str, Any]
