"""Environment-backed configuration for SignalForge."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any

from dotenv import load_dotenv

DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_USER_AGENT = "SignalForge/0.1 (public-web-research)"


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings.

    Secrets are read only from the environment.  CLI flags are applied by
    :func:`with_cli_overrides` so the same settings object can be used by the
    crawler, LLM client and output layer.
    """

    groq_api_key: str | None = field(default=None, repr=False)
    llm_model: str = DEFAULT_LLM_MODEL
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    max_pages_per_domain: int = 8
    page_timeout_ms: int = 30_000
    navigation_timeout_ms: int = 20_000
    max_concurrent_domains: int = 2
    max_retries: int = 2
    max_content_chars_per_page: int = 12_000
    max_context_chars: int = 45_000
    max_raw_html_chars: int = 1_000_000
    user_agent: str = DEFAULT_USER_AGENT
    llm_max_tokens: int = 2_000
    llm_input_cost_per_million: float | None = None
    llm_output_cost_per_million: float | None = None
    tavily_api_key: str | None = field(default=None, repr=False)
    enable_search: bool = False
    robots_timeout_seconds: float = 5.0
    domain_timeout_seconds: float = 180.0

    def __post_init__(self) -> None:
        if self.max_pages_per_domain < 1:
            raise ValueError("max_pages_per_domain must be at least 1")
        if self.max_concurrent_domains < 1:
            raise ValueError("max_concurrent_domains must be at least 1")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if self.page_timeout_ms < 1_000 or self.navigation_timeout_ms < 1_000:
            raise ValueError("page and navigation timeouts must be at least 1000 milliseconds")
        if self.domain_timeout_seconds < 5:
            raise ValueError("domain_timeout_seconds must be at least 5 seconds")
        self.validate_base()

    @classmethod
    def from_env(cls) -> Settings:
        """Load and validate settings from `.env` and process environment."""

        load_dotenv()
        input_price = os.getenv("LLM_INPUT_COST_PER_MILLION")
        output_price = os.getenv("LLM_OUTPUT_COST_PER_MILLION")
        settings = cls(
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            llm_model=os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL,
            llm_base_url=os.getenv("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL,
            max_pages_per_domain=_env_int("MAX_PAGES_PER_DOMAIN", 8, minimum=1),
            page_timeout_ms=_env_int("PAGE_TIMEOUT", 30_000, minimum=1_000),
            navigation_timeout_ms=_env_int("NAVIGATION_TIMEOUT", 20_000, minimum=1_000),
            max_concurrent_domains=_env_int("MAX_CONCURRENT_DOMAINS", 2, minimum=1),
            max_retries=_env_int("MAX_RETRIES", 2, minimum=0),
            max_content_chars_per_page=_env_int("MAX_CONTENT_CHARS_PER_PAGE", 12_000, minimum=500),
            max_context_chars=_env_int("MAX_CONTEXT_CHARS", 45_000, minimum=2_000),
            max_raw_html_chars=_env_int("MAX_RAW_HTML_CHARS", 1_000_000, minimum=50_000),
            user_agent=os.getenv("USER_AGENT") or DEFAULT_USER_AGENT,
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", 2_000, minimum=128),
            llm_input_cost_per_million=(float(input_price) if input_price else None),
            llm_output_cost_per_million=(float(output_price) if output_price else None),
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            enable_search=os.getenv("ENABLE_SEARCH", "false").lower() in {"1", "true", "yes"},
            robots_timeout_seconds=_env_float("ROBOTS_TIMEOUT", 5.0, minimum=0.5),
            domain_timeout_seconds=_env_float("DOMAIN_TIMEOUT", 180.0, minimum=5.0),
        )
        settings.validate_base()
        return settings

    def validate_base(self) -> None:
        """Validate configuration that is independent of whether LLM is enabled."""

        if not self.llm_model.strip():
            raise ValueError("LLM_MODEL must not be empty")
        if not self.llm_base_url.startswith(("http://", "https://")):
            raise ValueError("LLM_BASE_URL must be an HTTP(S) URL")
        if self.llm_input_cost_per_million is not None and (
            not math.isfinite(self.llm_input_cost_per_million) or self.llm_input_cost_per_million < 0
        ):
            raise ValueError("LLM_INPUT_COST_PER_MILLION cannot be negative")
        if self.llm_output_cost_per_million is not None and (
            not math.isfinite(self.llm_output_cost_per_million) or self.llm_output_cost_per_million < 0
        ):
            raise ValueError("LLM_OUTPUT_COST_PER_MILLION cannot be negative")

    def validate_for_llm(self) -> None:
        """Raise a clear error when LLM mode was requested without credentials."""

        self.validate_base()
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is required unless --no-llm is used")

    def with_cli_overrides(self, values: dict[str, Any]) -> Settings:
        """Return a copy with non-None CLI values applied."""

        updates: dict[str, Any] = {}
        if values.get("max_pages") is not None:
            updates["max_pages_per_domain"] = values["max_pages"]
        if values.get("timeout") is not None:
            updates["page_timeout_ms"] = values["timeout"]
        if values.get("model") is not None:
            updates["llm_model"] = values["model"]
        if "max_pages_per_domain" in updates and updates["max_pages_per_domain"] < 1:
            raise ValueError("--max-pages must be at least 1")
        if "page_timeout_ms" in updates and updates["page_timeout_ms"] < 1_000:
            raise ValueError("--timeout must be at least 1000 milliseconds")
        result = replace(self, **updates)
        result.validate_base()
        return result
