from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class MissingSecretError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "openai"
    model: str = "gpt-4.1-mini"
    base_url: str | None = None
    hf_provider: str | None = None


def load_env_file(path: str | Path = ".env", override: bool = False) -> None:
    """Load KEY=VALUE pairs from a local .env file without an extra dependency."""

    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _unquote(value.strip())
        if override or key not in os.environ:
            os.environ[key] = value


def llm_settings_from_env() -> LLMSettings:
    return LLMSettings(
        provider=os.getenv("AGENT_LLM_PROVIDER", "openai").strip().lower(),
        model=os.getenv("AGENT_LLM_MODEL", "gpt-4.1-mini").strip(),
        base_url=os.getenv("AGENT_LLM_BASE_URL"),
        hf_provider=os.getenv("HUGGINGFACE_PROVIDER") or os.getenv("HF_PROVIDER"),
    )


def require_secret(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise MissingSecretError(f"Missing required secret: {name}")
    return value


def create_llm_from_env():
    """Create an LLM adapter from env vars.

    Expected variables:
      AGENT_LLM_PROVIDER=openai|anthropic|huggingface|llama_hf|gemini|ollama
      AGENT_LLM_MODEL=<provider model name>
      OPENAI_API_KEY / ANTHROPIC_API_KEY / HUGGINGFACEHUB_API_TOKEN / GEMINI_API_KEY
    """

    settings = llm_settings_from_env()
    if settings.provider == "openai":
        from dummy_agent.adapters import OpenAILLM

        return OpenAILLM(model=settings.model, api_key=require_secret("OPENAI_API_KEY"))
    if settings.provider == "anthropic":
        from dummy_agent.adapters import AnthropicLLM

        return AnthropicLLM(model=settings.model, api_key=require_secret("ANTHROPIC_API_KEY"))
    if settings.provider in {"huggingface", "hf", "llama_hf", "llama-hf"}:
        from dummy_agent.adapters import HuggingFaceLLM

        return HuggingFaceLLM(
            model=settings.model,
            provider=settings.hf_provider,
            token=_first_secret("HUGGINGFACEHUB_API_TOKEN", "HF_TOKEN"),
        )
    if settings.provider in {"gemini", "google"}:
        from dummy_agent.adapters import GeminiLLM

        return GeminiLLM(model=settings.model, api_key=_first_secret("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    if settings.provider in {"ollama", "llama", "local"}:
        from dummy_agent.adapters import OllamaLLM

        return OllamaLLM(
            model=settings.model,
            base_url=settings.base_url or "http://localhost:11434",
            num_ctx=_optional_int(os.getenv("AGENT_LLM_CONTEXT")),
        )
    raise ValueError(f"Unsupported AGENT_LLM_PROVIDER: {settings.provider}")


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _first_secret(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    raise MissingSecretError(f"Missing required secret. Set one of: {', '.join(names)}")


def _optional_int(value: str | None) -> int | None:
    return int(value) if value else None
