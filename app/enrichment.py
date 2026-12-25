"""Pipeline orchestration: crawl, deterministic extraction, LLM validation and scoring."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError

from .confidence import ConfidenceResult, calculate_confidence
from .config import Settings
from .content_extractor import build_llm_context
from .cost_tracker import UsageRecord
from .crawler import CrawlResult, Crawler, PageCapture
from .email_extractor import EmailEvidence, extract_email_evidence, merge_email_evidence
from .llm_client import LLMClient, LLMExtractionError, LLMResult
from .logger import log_event
from .search_client import SearchError, SearchHint, TavilySearchClient
from .schemas import CompanyEnrichment, CrawlMetadata, Evidence, PageExtractionMetadata, TeamMember, UsageMetadata
from .utils import dedupe_strings, normalize_domain, normalize_url, sentence_count_is_two


ProgressCallback = Callable[[int, int, CompanyEnrichment], Any]


@dataclass(frozen=True, slots=True)
class _SanitizedLLM:
    company_name: str | None
    company_overview: str | None
    target_audience: list[str]
    products_and_services: list[str]
    team_members: list[TeamMember]
    sources: list[Evidence]
    errors: list[str]


def _canonical_url(url: str, root_domain: str) -> str:
    """Use a stable source key while preserving actual source URLs in output."""

    normalized = normalize_url(url)
    parsed = urlsplit(normalized)
    host = parsed.hostname or root_domain
    if host.startswith("www."):
        host = host[4:]
    return urlunsplit((parsed.scheme, host, parsed.path or "/", parsed.query, ""))


def _normalized_for_match(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


class EnrichmentPipeline:
    """Coordinate independent domain jobs while isolating failures per domain."""

    def __init__(
        self,
        settings: Settings,
        *,
        crawler: Crawler | None = None,
        llm_client: LLMClient | None = None,
        search_client: TavilySearchClient | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)
        self.crawler = crawler or Crawler(settings, logger=self.logger)
        self.llm_client = llm_client
        self.search_client = search_client

    @staticmethod
    def _email_sources(items: list[EmailEvidence]) -> list[Evidence]:
        return [
            Evidence(
                field_name="contact_emails",
                extracted_value=item.address,
                source_url=item.source_url,
                supporting_quote=item.supporting_quote or item.address,
            )
            for item in items
        ]

    @staticmethod
    def _page_maps(crawl: CrawlResult, domain: str) -> tuple[dict[str, PageCapture], dict[str, str]]:
        page_by_key: dict[str, PageCapture] = {}
        text_by_key: dict[str, str] = {}
        for page in crawl.successful_pages:
            actual_url = page.extracted.url if page.extracted else page.final_url or page.url
            try:
                key = _canonical_url(actual_url, domain)
            except ValueError:
                continue
            page_by_key[key] = page
            text = page.extracted.text if page.extracted else ""
            text_by_key[key] = _normalized_for_match(text)
        return page_by_key, text_by_key

    def _sanitize_llm(self, llm: LLMResult, crawl: CrawlResult, domain: str) -> _SanitizedLLM:
        """Keep only model claims whose quote and URL match retrieved page content."""

        extraction = llm.extraction
        page_by_key, text_by_key = self._page_maps(crawl, domain)
        errors: list[str] = []
        valid_sources: list[Evidence] = []
        allowed_fields = {
            "company_name",
            "company_overview",
            "target_audience",
            "products_and_services",
            "team_members",
            "team_member",
        }
        for source in extraction.sources:
            if source.source_type != "website" or source.field_name not in allowed_fields:
                continue
            try:
                key = _canonical_url(source.source_url, domain)
            except ValueError:
                continue
            quote = _normalized_for_match(source.supporting_quote)
            if key not in page_by_key or not quote or quote not in text_by_key.get(key, ""):
                continue
            actual_url = page_by_key[key].extracted.url if page_by_key[key].extracted else source.source_url
            valid_sources.append(source.model_copy(update={"source_url": actual_url}))

        def supported(field_name: str) -> bool:
            return any(item.field_name == field_name for item in valid_sources)

        def supported_values(values: list[str], field_name: str) -> list[str]:
            source_keys = []
            for item in valid_sources:
                if item.field_name != field_name:
                    continue
                try:
                    source_keys.append(_canonical_url(item.source_url, domain))
                except ValueError:
                    continue
            source_text = " ".join(text_by_key.get(key, "") for key in source_keys)
            return [value for value in dedupe_strings(values) if _normalized_for_match(value) in source_text]

        company_name = (
            extraction.company_name.strip() if extraction.company_name and supported("company_name") else None
        )
        if company_name:
            company_name_text = " ".join(
                text_by_key.get(_canonical_url(item.source_url, domain), "")
                for item in valid_sources
                if item.field_name == "company_name"
            )
            if _normalized_for_match(company_name) not in company_name_text:
                company_name = None
        overview = (
            extraction.company_overview.strip()
            if extraction.company_overview and supported("company_overview")
            else None
        )
        if overview and not sentence_count_is_two(overview):
            errors.append("LLM overview was discarded because it was not exactly two sentences")
            overview = None
        audience = (
            supported_values(extraction.target_audience, "target_audience")
            if supported("target_audience")
            else []
        )
        products = (
            supported_values(extraction.products_and_services, "products_and_services")
            if supported("products_and_services")
            else []
        )

        members: list[TeamMember] = []
        for member in extraction.team_members:
            try:
                member_key = _canonical_url(member.source_url, domain)
            except ValueError:
                continue
            page = page_by_key.get(member_key)
            page_text = text_by_key.get(member_key, "")
            name = _normalized_for_match(member.name)
            has_member_source = any(
                source.field_name in {"team_members", "team_member"}
                and _canonical_url(source.source_url, domain) == member_key
                for source in valid_sources
            )
            if page is None or not has_member_source or name not in page_text:
                continue
            role = member.role.strip() if member.role and _normalized_for_match(member.role) in page_text else None
            linkedin = member.linkedin_url
            if linkedin:
                raw_html = page.html.lower()
                if linkedin.lower() not in raw_html:
                    linkedin = None
            try:
                members.append(
                    TeamMember(
                        name=member.name.strip(),
                        role=role,
                        linkedin_url=linkedin,
                        source_url=page.extracted.url if page.extracted else member.source_url,
                    )
                )
            except ValidationError:
                continue

        return _SanitizedLLM(company_name, overview, audience, products, members, valid_sources, errors)

    def _empty_failure(self, domain_value: str, error: str) -> CompanyEnrichment:
        output_domain = domain_value.strip() or "invalid-domain"
        confidence = calculate_confidence(
            company_overview=None,
            target_audience=[],
            products_and_services=[],
            contact_emails=[],
            team_members=[],
            sources=[],
            pages_attempted=0,
            pages_succeeded=0,
            pages_failed=0,
            errors=[error],
        )
        return CompanyEnrichment(
            domain=output_domain,
            confidence_score=confidence.score,
            confidence_reason=confidence.reason,
            processing_status="failed",
            errors=[error],
            crawl_metadata=CrawlMetadata(
                pages_discovered=0,
                pages_attempted=0,
                pages_succeeded=0,
                pages_failed=0,
                total_characters_extracted=0,
                crawl_duration_seconds=0,
            ),
            usage_metadata=UsageMetadata(),
        )

    @staticmethod
    def _page_stats(crawl: CrawlResult) -> list[PageExtractionMetadata]:
        return [
            PageExtractionMetadata(
                url=page.extracted.url if page.extracted else page.final_url or page.url,
                status_code=page.status_code,
                characters=page.extracted.characters if page.extracted else 0,
                words=page.extracted.words if page.extracted else 0,
                method=page.extracted.method if page.extracted else None,
                succeeded=page.succeeded,
                error=page.error,
            )
            for page in crawl.pages
        ]

    @staticmethod
    def _apply_search_hints(
        members: list[TeamMember],
        hints: list[SearchHint],
    ) -> tuple[list[TeamMember], list[Evidence]]:
        """Attach external LinkedIn hints only to already-supported people."""

        evidence: list[Evidence] = []
        updated = list(members)
        for hint in hints:
            searchable = f"{hint.title} {hint.snippet}".casefold()
            for index, member in enumerate(updated):
                if member.linkedin_url or member.name.casefold() not in searchable:
                    continue
                try:
                    updated[index] = TeamMember(
                        name=member.name,
                        role=member.role,
                        linkedin_url=hint.url,
                        source_url=member.source_url,
                    )
                except ValidationError:
                    continue
                evidence.append(
                    Evidence(
                        field_name="team_members",
                        extracted_value=f"{member.name}: {hint.url}",
                        source_url=hint.url,
                        supporting_quote=hint.snippet or hint.title or hint.url,
                        source_type="search",
                    )
                )
                break
        return updated, evidence

    async def process_domain(self, domain_value: str, *, use_llm: bool = True) -> CompanyEnrichment:
        """Process one domain and always return a schema-valid record."""

        try:
            domain = normalize_domain(domain_value)
        except ValueError as exc:
            return self._empty_failure(str(domain_value), f"Invalid domain: {exc}")

        crawl = await self.crawler.crawl(domain)
        errors = list(crawl.errors)
        email_items: list[EmailEvidence] = []
        for page in crawl.successful_pages:
            email_items.extend(extract_email_evidence(page.html, page.extracted.url if page.extracted else page.url))
        email_items = merge_email_evidence(email_items)
        contact_emails = [item.address for item in email_items]
        sources = self._email_sources(email_items)
        company_name: str | None = None
        overview: str | None = None
        audience: list[str] = []
        products: list[str] = []
        members: list[TeamMember] = []
        usage = UsageRecord(model=None, input_tokens=None, output_tokens=None, estimated_cost_usd=None)

        if use_llm:
            if not crawl.successful_pages:
                errors.append("LLM enrichment skipped because no page was successfully extracted")
            elif self.llm_client is None:
                errors.append("LLM enrichment requested but no configured client is available")
            else:
                context = build_llm_context(
                    [page.extracted for page in crawl.successful_pages if page.extracted],
                    max_chars=self.settings.max_context_chars,
                )
                try:
                    llm_result = await asyncio.to_thread(self.llm_client.extract, domain, context)
                    usage = llm_result.usage
                    sanitized = self._sanitize_llm(llm_result, crawl, domain)
                    if not sanitized.sources and (
                        llm_result.extraction.company_name
                        or llm_result.extraction.company_overview
                        or llm_result.extraction.target_audience
                        or llm_result.extraction.products_and_services
                        or llm_result.extraction.team_members
                    ):
                        errors.append("LLM enrichment produced no traceable claims")
                    errors.extend(sanitized.errors)
                    company_name = sanitized.company_name
                    overview = sanitized.company_overview
                    audience = sanitized.target_audience
                    products = sanitized.products_and_services
                    members = sanitized.team_members
                    sources.extend(sanitized.sources)
                    if self.settings.enable_search and self.search_client and company_name:
                        try:
                            hints = await self.search_client.search_leadership(company_name, domain)
                            members, search_sources = self._apply_search_hints(members, hints)
                            sources.extend(search_sources)
                        except SearchError as exc:
                            errors.append(f"Search enrichment failed: {exc}")
                except LLMExtractionError as exc:
                    errors.append(f"LLM enrichment failed: {exc}")
                except Exception as exc:
                    errors.append(f"LLM enrichment failed unexpectedly: {type(exc).__name__}: {str(exc)[:240]}")
        else:
            errors.append("LLM disabled by request; result contains crawl and deterministic email evidence only")

        confidence: ConfidenceResult = calculate_confidence(
            company_overview=overview,
            target_audience=audience,
            products_and_services=products,
            contact_emails=contact_emails,
            team_members=members,
            sources=sources,
            pages_attempted=crawl.pages_attempted,
            pages_succeeded=crawl.pages_succeeded,
            pages_failed=crawl.pages_failed,
            errors=errors,
        )
        if crawl.pages_succeeded == 0:
            status = "failed"
        elif not use_llm or any(error.lower().startswith("llm enrichment") for error in errors):
            status = "partial"
        elif crawl.pages_failed or errors:
            status = "partial"
        else:
            status = "success"
        record = CompanyEnrichment(
            domain=domain,
            company_name=company_name,
            company_overview=overview,
            target_audience=audience,
            products_and_services=products,
            contact_emails=contact_emails,
            team_members=members,
            confidence_score=confidence.score,
            confidence_reason=confidence.reason,
            sources=sources,
            processing_status=status,
            errors=errors,
            crawl_metadata=CrawlMetadata(
                pages_discovered=crawl.pages_discovered,
                pages_attempted=crawl.pages_attempted,
                pages_succeeded=crawl.pages_succeeded,
                pages_failed=crawl.pages_failed,
                total_characters_extracted=crawl.total_characters_extracted,
                crawl_duration_seconds=crawl.duration_seconds,
                browser_used=crawl.browser_used,
                page_stats=self._page_stats(crawl),
            ),
            usage_metadata=UsageMetadata(
                model=usage.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                estimated_cost_usd=usage.estimated_cost_usd,
                usage_available=usage.available,
                processing_duration_seconds=usage.duration_seconds if usage.duration_seconds else None,
            ),
        )
        log_event(
            self.logger,
            logging.INFO,
            "Domain processed",
            domain=domain,
            status=record.processing_status,
            pages_succeeded=crawl.pages_succeeded,
            pages_failed=crawl.pages_failed,
            confidence=record.confidence_score,
        )
        return record

    async def process_many(
        self,
        domains: list[str],
        *,
        use_llm: bool = True,
        on_complete: ProgressCallback | None = None,
    ) -> list[CompanyEnrichment]:
        """Run domain jobs with a configured concurrency cap and preserve input order."""

        semaphore = asyncio.Semaphore(self.settings.max_concurrent_domains)

        async def run_one(index: int, value: str) -> tuple[int, CompanyEnrichment]:
            async with semaphore:
                try:
                    result = await self.process_domain(value, use_llm=use_llm)
                except Exception as exc:
                    result = self._empty_failure(
                        value,
                        f"Unhandled domain error: {type(exc).__name__}: {str(exc)[:240]}",
                    )
                if on_complete is not None:
                    try:
                        on_complete(index, len(domains), result)
                    except Exception as exc:
                        log_event(
                            self.logger,
                            logging.DEBUG,
                            "Progress callback failed",
                            error=str(exc)[:160],
                        )
                return index, result

        pairs = await asyncio.gather(*(run_one(index, domain) for index, domain in enumerate(domains)))
        pairs.sort(key=lambda pair: pair[0])
        return [result for _, result in pairs]
