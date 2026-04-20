from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from dummy_agent.redaction import redact
from dummy_agent.spm_analysis_models import SPMAnalysisPlan, SPMAnalysisRequest, SPMAnalysisResult


class SPMAnalysisMemory:
    """Small JSONL memory for SPM analysis workflows and user feedback."""

    def __init__(self, directory: str | Path = ".agent_memory/spm_analysis") -> None:
        self.directory = Path(directory)
        self.runs_path = self.directory / "runs.jsonl"
        self.feedback_path = self.directory / "feedback.jsonl"
        self.lessons_path = self.directory / "lessons.jsonl"
        self.attempts_path = self.directory / "attempts.jsonl"
        self.directory.mkdir(parents=True, exist_ok=True)

    def recall(self, query: str, *, limit: int = 5) -> list[str]:
        terms = _terms(query)
        candidates: list[tuple[float, str]] = []

        for item in self._read_jsonl(self.lessons_path):
            text = str(item.get("text", ""))
            score = _score(terms, text) + 0.25
            if score > 0:
                candidates.append((score, text))

        for item in self._read_jsonl(self.feedback_path):
            text = _feedback_text(item)
            score = _score(terms, text) + 0.15
            if score > 0:
                candidates.append((score, text))

        for item in self._read_jsonl(self.runs_path):
            text = _run_text(item)
            score = _score(terms, text)
            if score > 0:
                candidates.append((score, text))

        return [text for _, text in sorted(candidates, key=lambda pair: pair[0], reverse=True)[:limit]]

    def recall_session(self, session_id: str | None, *, limit: int = 5) -> list[dict[str, Any]]:
        if not session_id:
            return []
        attempts = [
            item
            for item in self._read_jsonl(self.attempts_path)
            if str(item.get("session_id", "")) == str(session_id)
        ]
        attempts = sorted(attempts, key=lambda item: float(item.get("created_at", 0.0)))
        return [_compact_attempt(item) for item in attempts[-limit:]]

    def record_result(self, request: SPMAnalysisRequest, result: SPMAnalysisResult) -> None:
        item = redact(
            {
                "id": str(uuid4()),
                "created_at": time.time(),
                "query": request.query,
                "session_id": request.session_id,
                "context": request.context,
                "plan": asdict(result.plan),
                "metrics": result.metrics,
                "interpretation": result.interpretation,
                "uncertainty": result.uncertainty,
            }
        )
        self._append_jsonl(self.runs_path, item)
        self.add_lesson(_lesson_from_result(result), metadata={"source": "auto", "query": request.query})
        if request.session_id:
            self.record_attempt(session_id=request.session_id, request=request, result=result, feedback=request.user_feedback)

    def record_feedback(
        self,
        *,
        query: str,
        feedback: str,
        plan: SPMAnalysisPlan | None = None,
        metrics: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> None:
        item = redact(
            {
                "id": str(uuid4()),
                "created_at": time.time(),
                "session_id": session_id,
                "query": query,
                "feedback": feedback,
                "plan_goal": plan.goal if plan else None,
                "selected_channel": plan.selected_channel if plan else None,
                "metrics": metrics or {},
                "suggested_adjustments": feedback_adjustments(feedback),
            }
        )
        self._append_jsonl(self.feedback_path, item)
        adjustments = ", ".join(item["suggested_adjustments"]) or "review thresholds and channel choice"
        self.add_lesson(
            f"For query '{query}', user feedback was '{feedback}'. Next attempt should consider: {adjustments}.",
            metadata={"source": "feedback", "session_id": session_id},
        )

    def record_attempt(
        self,
        *,
        session_id: str,
        request: SPMAnalysisRequest,
        result: SPMAnalysisResult,
        feedback: str | None = None,
    ) -> None:
        item = redact(
            {
                "id": str(uuid4()),
                "created_at": time.time(),
                "session_id": session_id,
                "query": request.query,
                "feedback": feedback,
                "selected_channel": result.plan.selected_channel,
                "supporting_channels": result.plan.supporting_channels,
                "steps": [_compact_step(step) for step in result.plan.steps],
                "metrics": result.metrics,
                "suggested_adjustments": feedback_adjustments(feedback or ""),
            }
        )
        self._append_jsonl(self.attempts_path, item)

    def add_lesson(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        self._append_jsonl(
            self.lessons_path,
            redact({"id": str(uuid4()), "created_at": time.time(), "text": text, "metadata": metadata or {}}),
        )

    def _append_jsonl(self, path: Path, item: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n")

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records


def feedback_adjustments(feedback: str) -> list[str]:
    text = feedback.lower()
    adjustments: list[str] = []
    if any(word in text for word in ("noise", "noisy", "false", "too many")):
        adjustments.extend(["increase threshold percentile", "increase min_component_pixels", "apply gaussian or median filtering"])
    if any(word in text for word in ("miss", "missing", "weak", "too few")):
        adjustments.extend(["lower threshold percentile", "try scharr or canny_simple edges", "compare supporting channels"])
    if any(word in text for word in ("line", "stripe", "scan")):
        adjustments.extend(["apply line_median_subtract before edge detection", "raise min_component_pixels"])
    if any(word in text for word in ("thick", "wide")):
        adjustments.append("use skeletonize_simple after segmentation")
    if any(word in text for word in ("broken", "disconnected", "gap")):
        adjustments.append("use close morphology before skeletonization")
    return _dedupe(adjustments)


def _lesson_from_result(result: SPMAnalysisResult) -> str:
    metrics = result.metrics
    return (
        f"SPM workflow for '{result.query}' used channel {result.plan.selected_channel}, "
        f"{len(result.plan.steps)} steps, mask_fraction={metrics.get('mask_fraction')}, "
        f"component_count={metrics.get('component_count')}."
    )


def _feedback_text(item: dict[str, Any]) -> str:
    adjustments = ", ".join(item.get("suggested_adjustments", []))
    return f"Query: {item.get('query', '')} Feedback: {item.get('feedback', '')} Adjustments: {adjustments}"


def _run_text(item: dict[str, Any]) -> str:
    plan = item.get("plan", {})
    return (
        f"Query: {item.get('query', '')} Goal: {plan.get('goal', '')} "
        f"Channel: {plan.get('selected_channel', '')} Metrics: {item.get('metrics', {})}"
    )


def _compact_attempt(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "attempt_id": item.get("id"),
        "query": item.get("query"),
        "selected_channel": item.get("selected_channel"),
        "supporting_channels": item.get("supporting_channels", []),
        "steps": item.get("steps", []),
        "metrics": _compact_metrics(item.get("metrics", {})),
        "feedback": item.get("feedback"),
        "suggested_adjustments": item.get("suggested_adjustments", []),
    }


def _compact_step(step: Any) -> dict[str, Any]:
    name = getattr(step, "tool_name", "")
    arguments = getattr(step, "arguments", {})
    if not isinstance(arguments, dict):
        arguments = {}
    return {
        "tool_name": name,
        "arguments": {
            key: value
            for key, value in arguments.items()
            if key not in {"spm_json", "image_json", "mask_json"} and isinstance(value, (str, int, float, bool, list))
        },
    }


def _compact_metrics(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    keep = ("mask_fraction", "mask_pixels", "component_count", "tool_count")
    return {key: metrics[key] for key in keep if key in metrics}


def _terms(text: str) -> set[str]:
    return {term.strip(".,:;!?()[]{}\"'").lower() for term in text.split() if len(term.strip()) > 2}


def _score(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    text_terms = _terms(text)
    if not text_terms:
        return 0.0
    return len(query_terms & text_terms) / len(query_terms)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
