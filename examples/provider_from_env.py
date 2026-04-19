from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dummy_agent import JsonlMemoryStore, UniversalAgent, create_llm_from_env, load_env_file
from dummy_agent.prompts import PromptSections


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_env_file(project_root / ".env")

    llm = create_llm_from_env()
    memory = JsonlMemoryStore(project_root / ".agent_memory")
    prompts = PromptSections(
        system="You are a concise universal agent.",
        tool_policy="Use tools only when they improve reliability.",
        domain="Answer directly unless the task requires a workflow.",
    )
    agent = UniversalAgent(llm=llm, prompts=prompts, memory=memory)
    result = agent.run("Say hello and name the provider-independent interface you are using.")
    print(result.final)
    print(f"\nPerformance: {len(result.llm_calls)} LLM calls, {result.duration_ms} ms")


if __name__ == "__main__":
    main()
