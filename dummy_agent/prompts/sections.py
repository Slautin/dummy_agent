from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptSections:
    system: str
    tool_policy: str = ""
    domain: str = ""


def build_system_prompt(sections: PromptSections) -> str:
    parts = [
        ("System", sections.system),
        ("Tool Policy", sections.tool_policy),
        ("Domain", sections.domain),
    ]
    return "\n\n".join(f"## {title}\n{text.strip()}" for title, text in parts if text.strip())
