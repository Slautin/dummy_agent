from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, time
from uuid import uuid4

from dummy_agent.llm import BaseLLM, LLMResponse, Message
from dummy_agent.memory import AgentMemory, LLMCallRecord, RunRecord, ToolCallRecord, build_memory_context
from dummy_agent.prompts import PromptSections, build_system_prompt
from dummy_agent.tools import ToolRegistry


@dataclass(frozen=True)
class AgentRun:
    final: str
    messages: list[Message]
    response: LLMResponse
    run_id: str
    duration_ms: float
    llm_calls: list[LLMCallRecord]
    tool_calls: list[ToolCallRecord]
    retrieved_memory: list[str]
    iterations: int
    ok: bool = True
    error: str | None = None


class UniversalAgent:
    def __init__(
        self,
        llm: BaseLLM,
        tools: ToolRegistry | None = None,
        prompts: PromptSections | None = None,
        memory: AgentMemory | None = None,
        max_tool_iterations: int = 5,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.prompts = prompts or PromptSections(system="You are a helpful, concise agent.")
        self.memory = memory
        self.max_tool_iterations = max_tool_iterations

    def run(self, user_input: str) -> AgentRun:
        run_id = str(uuid4())
        started_at = time()
        started = perf_counter()
        llm_records: list[LLMCallRecord] = []
        tool_records: list[ToolCallRecord] = []
        iterations = 0
        recalled = self.memory.recall(user_input) if self.memory else []
        retrieved_memory = [item.text for item in recalled]
        memory_context = build_memory_context(recalled)
        system_prompt = build_system_prompt(self.prompts)
        if memory_context:
            system_prompt = f"{system_prompt}\n\n{memory_context}"
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_input),
        ]

        response = LLMResponse()
        try:
            for iterations in range(1, self.max_tool_iterations + 2):
                tool_schemas = self.tools.schemas()
                llm_started = perf_counter()
                try:
                    response = self.llm.chat(messages, tools=tool_schemas)
                except Exception as exc:
                    llm_records.append(
                        LLMCallRecord(
                            provider=_provider_name(self.llm),
                            model=_model_name(self.llm),
                            duration_ms=_elapsed_ms(llm_started),
                            tool_schema_count=len(tool_schemas),
                            requested_tool_count=0,
                            ok=False,
                            error=str(exc),
                        )
                    )
                    raise
                llm_records.append(
                    LLMCallRecord(
                        provider=_provider_name(self.llm),
                        model=_model_name(self.llm),
                        duration_ms=_elapsed_ms(llm_started),
                        tool_schema_count=len(tool_schemas),
                        requested_tool_count=len(response.tool_calls),
                        usage=response.usage,
                    )
                )
                messages.append(Message(role="assistant", content=response.content, tool_calls=response.tool_calls))

                if not response.wants_tools:
                    return self._finish_run(
                        run_id=run_id,
                        started_at=started_at,
                        started=started,
                        user_input=user_input,
                        final=response.content,
                        messages=messages,
                        response=response,
                        llm_records=llm_records,
                        tool_records=tool_records,
                        retrieved_memory=retrieved_memory,
                        iterations=iterations,
                    )

                for tool_call in response.tool_calls:
                    tool_started = perf_counter()
                    try:
                        result = self.tools.run(tool_call.name, tool_call.arguments)
                    except Exception as exc:
                        tool_records.append(
                            ToolCallRecord(
                                name=tool_call.name,
                                arguments=tool_call.arguments,
                                content="",
                                duration_ms=_elapsed_ms(tool_started),
                                ok=False,
                                error=str(exc),
                            )
                        )
                        raise
                    tool_record = ToolCallRecord(
                        name=tool_call.name,
                        arguments=tool_call.arguments,
                        content=result.content,
                        duration_ms=_elapsed_ms(tool_started),
                    )
                    tool_records.append(tool_record)
                    messages.append(
                        Message(
                            role="tool",
                            name=tool_call.name,
                            tool_call_id=tool_call.id,
                            content=result.content,
                        )
                    )
        except Exception as exc:
            return self._finish_run(
                run_id=run_id,
                started_at=started_at,
                started=started,
                user_input=user_input,
                final="Agent run failed.",
                messages=messages,
                response=response,
                llm_records=llm_records,
                tool_records=tool_records,
                retrieved_memory=retrieved_memory,
                iterations=iterations,
                ok=False,
                error=str(exc),
            )

        return self._finish_run(
            run_id=run_id,
            started_at=started_at,
            started=started,
            user_input=user_input,
            final="Stopped before final answer: maximum tool iterations reached.",
            messages=messages,
            response=response,
            llm_records=llm_records,
            tool_records=tool_records,
            retrieved_memory=retrieved_memory,
            iterations=iterations,
            ok=False,
            error="Maximum tool iterations reached.",
        )

    def _finish_run(
        self,
        *,
        run_id: str,
        started_at: float,
        started: float,
        user_input: str,
        final: str,
        messages: list[Message],
        response: LLMResponse,
        llm_records: list[LLMCallRecord],
        tool_records: list[ToolCallRecord],
        retrieved_memory: list[str],
        iterations: int,
        ok: bool = True,
        error: str | None = None,
    ) -> AgentRun:
        duration_ms = _elapsed_ms(started)
        record = RunRecord(
            run_id=run_id,
            started_at=started_at,
            duration_ms=duration_ms,
            user_input=user_input,
            final=final,
            llm_calls=llm_records,
            tool_calls=tool_records,
            retrieved_memory=retrieved_memory,
            iterations=iterations,
            ok=ok,
            error=error,
        )
        if self.memory:
            self.memory.record_run(record)
        return AgentRun(
            final=final,
            messages=messages,
            response=response,
            run_id=run_id,
            duration_ms=duration_ms,
            llm_calls=llm_records,
            tool_calls=tool_records,
            retrieved_memory=retrieved_memory,
            iterations=iterations,
            ok=ok,
            error=error,
        )


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)


def _provider_name(llm: BaseLLM) -> str:
    return str(getattr(llm, "provider", llm.__class__.__name__))


def _model_name(llm: BaseLLM) -> str | None:
    model = getattr(llm, "model", None)
    return str(model) if model else None
