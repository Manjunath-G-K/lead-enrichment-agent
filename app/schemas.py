"""Pydantic v2 contracts for extracted data and run output."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .utils import is_http_url, sentence_count_is_two


EMAIL_FORMAT = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class TeamMember(BaseModel):
    """A person supported by first-party or explicitly marked external evidence."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=160)
    role: str | None = Field(default=None, max_length=160)
    linkedin_url: str | None = None
    source_url: str = Field(min_length=1)

    @field_validator("linkedin_url")
    @classmethod
    def validate_linkedin_url(cls, value: str | None) -> str | None:
        if value is not None and (not is_http_url(value) or "linkedin.com/" not in value.lower()):
            raise ValueError("linkedin_url must be a public LinkedIn HTTP(S) URL")
        return value

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        if not is_http_url(value):
            raise ValueError("source_url must be a public HTTP(S) URL")
        return value


class Evidence(BaseModel):
    """Traceable support for an extracted field."""

    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(min_length=1, max_length=80)
    extracted_value: str = Field(min_length=1, max_length=2_000)
    source_url: str = Field(min_length=1)
    supporting_quote: str = Field(min_length=1, max_length=1_000)
    source_type: Literal["website", "search"] = "website"

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        if not is_http_url(value):
            raise ValueError("evidence source_url must be a public HTTP(S) URL")
        return value


class PageExtractionMetadata(BaseModel):
    """Page-level extraction statistics retained for auditability."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1)
    status_code: int | None = Field(default=None, ge=100, le=599)
    characters: int = Field(ge=0)
    words: int = Field(ge=0)
    method: str | None = None
    succeeded: bool
    error: str | None = None


class CrawlMetadata(BaseModel):
    """Measured crawl outcomes for one domain."""

    model_config = ConfigDict(extra="forbid")

    pages_discovered: int = Field(ge=0)
    pages_attempted: int = Field(ge=0)
    pages_succeeded: int = Field(ge=0)
    pages_failed: int = Field(ge=0)
    total_characters_extracted: int = Field(ge=0)
    crawl_duration_seconds: float = Field(ge=0)
    browser_used: bool = False
    page_stats: list[PageExtractionMetadata] = Field(default_factory=list)


class UsageMetadata(BaseModel):
    """Provider-reported token usage and an optional configured price estimate."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    usage_available: bool = False
    processing_duration_seconds: float | None = Field(default=None, ge=0)


class CompanyEnrichment(BaseModel):
    """Final, evidence-backed enrichment record for one company."""

    model_config = ConfigDict(extra="forbid")

    domain: str = Field(min_length=1)
    company_name: str | None = Field(default=None, max_length=240)
    company_overview: str | None = Field(default=None, max_length=2_000)
    target_audience: list[str] = Field(default_factory=list)
    products_and_services: list[str] = Field(default_factory=list)
    contact_emails: list[str] = Field(default_factory=list)
    team_members: list[TeamMember] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_reason: str = Field(min_length=1, max_length=500)
    sources: list[Evidence] = Field(default_factory=list)
    processing_status: Literal["success", "partial", "failed"]
    errors: list[str] = Field(default_factory=list)
    crawl_metadata: CrawlMetadata
    usage_metadata: UsageMetadata

    @field_validator("contact_emails")
    @classmethod
    def contact_emails_are_well_formed(cls, values: list[str]) -> list[str]:
        if any(not EMAIL_FORMAT.fullmatch(value) for value in values):
            raise ValueError("contact_emails must contain valid email-shaped values")
        return values

    @field_validator("company_overview")
    @classmethod
    def overview_has_two_sentences_when_present(cls, value: str | None) -> str | None:
        if value is not None and not sentence_count_is_two(value):
            raise ValueError("company_overview must contain exactly two sentences")
        return value


class LLMTeamMember(BaseModel):
    """LLM-only intermediate person record."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=160)
    role: str | None = Field(default=None, max_length=160)
    linkedin_url: str | None = None
    source_url: str = Field(min_length=1)


class LLMExtraction(BaseModel):
    """The deliberately smaller schema requested from the model.

    Confidence, email addresses and processing metadata are calculated by the
    application rather than delegated to the model.
    """

    model_config = ConfigDict(extra="forbid")

    company_name: str | None = Field(default=None, max_length=240)
    company_overview: str | None = Field(default=None, max_length=2_000)
    target_audience: list[str] = Field(default_factory=list)
    products_and_services: list[str] = Field(default_factory=list)
    team_members: list[LLMTeamMember] = Field(default_factory=list)
    sources: list[Evidence] = Field(default_factory=list)

    @field_validator("company_overview")
    @classmethod
    def overview_has_two_sentences_when_present(cls, value: str | None) -> str | None:
        if value is not None and not sentence_count_is_two(value):
            raise ValueError("company_overview must contain exactly two sentences")
        return value


class RunOutput(BaseModel):
    """Machine-readable result for an entire CLI invocation."""

    model_config = ConfigDict(extra="forbid")

    generated_at: datetime
    companies: list[CompanyEnrichment]
    execution_time_seconds: float = Field(ge=0)
    total_input_tokens: int | None = Field(default=None, ge=0)
    total_output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    usage_available: bool = False
