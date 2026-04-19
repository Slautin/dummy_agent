from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from dummy_agent.redaction import redact


@dataclass(frozen=True)
class LLMCallRecord:
    provider: str
    model: str | None
    duration_ms: float
    tool_schema_count: int
    requested_tool_count: int
    ok: bool = True
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    content: str
    duration_ms: float
    ok: bool = True
    error: str | None = None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    started_at: float
    duration_ms: float
    user_input: str
    final: str
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    retrieved_memory: list[str] = field(default_factory=list)
    iterations: int = 0
    ok: bool = True
    error: str | None = None


@dataclass(frozen=True)
class MemoryItem:
    kind: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentMemory(Protocol):
    def recall(self, query: str, limit: int = 5) -> list[MemoryItem]:
        raise NotImplementedError

    def record_run(self, record: RunRecord) -> None:
        raise NotImplementedError

    def add_lesson(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        raise NotImplementedError


class JsonlMemoryStore:
    """Small persistent memory and performance log backed by JSONL files."""

    def __init__(self, directory: str | Path = ".agent_memory") -> None:
        self.directory = Path(directory)
        self.runs_path = self.directory / "runs.jsonl"
        self.lessons_path = self.directory / "lessons.jsonl"
        self.directory.mkdir(parents=True, exist_ok=True)

    def recall(self, query: str, limit: int = 5) -> list[MemoryItem]:
        query_terms = _terms(query)
        items: list[MemoryItem] = []

        for lesson in self._read_jsonl(self.lessons_path):
            text = str(lesson.get("text", ""))
            score = _score(query_terms, text) + 0.2
            if score > 0:
                items.append(MemoryItem(kind="lesson", text=text, score=score, metadata=lesson.get("metadata", {})))

        for run in self._read_jsonl(self.runs_path):
            text = _run_text(run)
            score = _score(query_terms, text)
            if score > 0:
                items.append(
                    MemoryItem(
                        kind="run",
                        text=text,
                        score=score,
                        metadata={
                            "run_id": run.get("run_id"),
                            "duration_ms": run.get("duration_ms"),
                            "ok": run.get("ok"),
                            "tool_count": len(run.get("tool_calls", [])),
                        },
                    )
                )

        return sorted(items, key=lambda item: item.score, reverse=True)[:limit]

    def record_run(self, record: RunRecord) -> None:
        self._append_jsonl(self.runs_path, redact(asdict(record)))
        for lesson in lessons_from_run(record):
            self.add_lesson(lesson, metadata={"run_id": record.run_id, "source": "auto"})

    def add_lesson(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        self._append_jsonl(
            self.lessons_path,
            redact(
                {
                "id": str(uuid4()),
                "created_at": time.time(),
                "text": text,
                "metadata": metadata or {},
                }
            ),
        )

    def _append_jsonl(self, path: Path, item: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n")

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    items.append(json.loads(line))
        return items


def build_memory_context(items: list[MemoryItem]) -> str:
    if not items:
        return ""
    lines = ["## Memory", "Relevant prior experience:"]
    for index, item in enumerate(items, start=1):
        lines.append(f"{index}. [{item.kind}] {item.text}")
    return "\n".join(lines)


def lessons_from_run(record: RunRecord) -> list[str]:
    lessons: list[str] = []
    if not record.ok and record.error:
        lessons.append(f"Previous run failed with: {record.error}")
    if record.tool_calls:
        tool_names = ", ".join(call.name for call in record.tool_calls)
        lessons.append(f"Previous successful workflow used tools: {tool_names}")
    slow_tools = [call.name for call in record.tool_calls if call.duration_ms >= 1000]
    if slow_tools:
        lessons.append(f"Previous run had slow tools: {', '.join(slow_tools)}")
    if record.iterations >= 3:
        lessons.append("Previous run needed several tool iterations; prefer planning tool use before calling tools.")
    return lessons


def _run_text(run: dict[str, Any]) -> str:
    tools = ", ".join(call.get("name", "") for call in run.get("tool_calls", []))
    return f"Input: {run.get('user_input', '')} Final: {run.get('final', '')} Tools: {tools}"


def _terms(text: str) -> set[str]:
    return {term.strip(".,:;!?()[]{}\"'").lower() for term in text.split() if len(term.strip()) > 2}


def _score(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    text_terms = _terms(text)
    if not text_terms:
        return 0.0
    return len(query_terms & text_terms) / len(query_terms)
