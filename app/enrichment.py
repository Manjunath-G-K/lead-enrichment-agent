"""Pipeline orchestration: crawl, deterministic extraction, LLM validation and scoring."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from .confidence import ConfidenceResult, calculate_confidence
from .config import Settings
from .content_extractor import build_llm_context, extract_affiliated_bios, extract_official_bios
from .cost_tracker import UsageRecord
from .crawler import Crawler, CrawlResult, PageCapture
from .discovery import page_topic
from .email_extractor import EmailEvidence, extract_email_evidence, merge_email_evidence
from .llm_client import LLMClient, LLMExtractionError, LLMResult
from .logger import log_event
from .schemas import CompanyEnrichment, CrawlMetadata, Evidence, PageExtractionMetadata, TeamMember, UsageMetadata
from .search_client import SearchError, SearchHint, TavilySearchClient
from .utils import (
    contains_phrase,
    count_sentences,
    dedupe_strings,
    is_same_domain_or_subdomain,
    normalize_domain,
    normalize_linkedin_profile,
    normalize_url,
    sentence_count_is_two,
)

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
    if not is_same_domain_or_subdomain(parsed.hostname or "", root_domain):
        raise ValueError("evidence URL is outside the company domain")
    return normalized


def _normalized_for_match(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _name_evidence_from_overview(domain: str, name: str, sources: list[Evidence]) -> Evidence | None:
    """Reuse a verified self-description when it explicitly identifies the domain's brand."""

    brand = re.sub(r"[^a-z0-9]", "", _normalized_for_match(name))
    if not brand or brand != domain.split(".")[0].replace("-", ""):
        return None
    prefixes = tuple(f"{_normalized_for_match(name)} is {article} " for article in ("a", "an", "the"))
    for source in sources:
        if (
            source.field_name == "company_overview"
            and page_topic(source.source_url) in {"home", "company"}
            and _normalized_for_match(source.extracted_value).startswith(prefixes)
        ):
            return source.model_copy(update={"field_name": "company_name", "extracted_value": name})
    return None


def _linked_profile(page: PageCapture, name: str, value: str | None) -> str | None:
    profile = normalize_linkedin_profile(value) if value else None
    if profile:
        for anchor in BeautifulSoup(page.html, "html.parser").select("a[href]"):
            label = f"{anchor.get_text(' ', strip=True)} {anchor.get('aria-label', '')}"
            if contains_phrase(label, name) and normalize_linkedin_profile(anchor["href"]) == profile:
                return profile
    return None


def _leadership_support(quote: str, name: str, role: str, affiliations: list[str]) -> tuple[bool, bool]:
    """Check for explicit affiliation in the passage rather than trusting page ownership."""

    links_to_company = False
    links_role = False
    for passage in re.split(r"(?<=[.!?])\s+|[\r\n;]", quote):
        if not contains_phrase(passage, name):
            continue
        for company in affiliations:
            if role and any(
                contains_phrase(passage, pattern)
                for pattern in (
                    f"{role} of {company}",
                    f"{role} at {company}",
                    f"{role}, {company}",
                    f"{company} {role}",
                    f"{company}'s {role}",
                    f"{company}’s {role}",
                )
            ):
                links_role = True
            if contains_phrase(passage, f"{name} founded {company}") or contains_phrase(
                passage, f"{name} co-founded {company}"
            ):
                links_to_company = True
    return links_to_company or links_role, links_role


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
        candidates: dict[tuple[str, str], list[Evidence]] = {}
        for source in extraction.sources:
            if source.source_type != "website":
                continue
            try:
                key = _canonical_url(source.source_url, domain)
            except ValueError:
                continue
            quote = _normalized_for_match(source.supporting_quote)
            value = _normalized_for_match(source.extracted_value)
            if not contains_phrase(text_by_key.get(key, ""), quote) or not contains_phrase(quote, value):
                continue
            page = page_by_key[key]
            actual_url = page.extracted.url if page.extracted else source.source_url
            field = "team_members" if source.field_name == "team_member" else source.field_name
            candidates.setdefault((field, value), []).append(
                source.model_copy(update={"field_name": field, "source_url": actual_url})
            )

        valid_sources: list[Evidence] = []

        def keep(field: str, value: str) -> bool:
            matching = candidates.get((field, _normalized_for_match(value)), [])
            valid_sources.extend(matching)
            return bool(matching)

        proposed_name = (extraction.company_name or "").strip()
        company_name = proposed_name if keep("company_name", proposed_name) else None
        overview = (extraction.company_overview or "").strip()
        if overview and not sentence_count_is_two(overview):
            errors.append("LLM overview was discarded because it was not exactly two sentences")
            overview = None
        if overview and not keep("company_overview", overview):
            normalized = _normalized_for_match(overview)
            sentences = {
                value: items
                for (field, value), items in candidates.items()
                if field == "company_overview" and value.endswith((".", "!", "?")) and count_sentences(value) == 1
            }
            for first, items in sentences.items():
                if normalized.startswith(first + " ") and (second := sentences.get(normalized[len(first) + 1 :])):
                    valid_sources.extend([*items, *second])
                    break
            else:
                overview = None
        if overview and company_name is None:
            identity = _name_evidence_from_overview(domain, proposed_name, valid_sources)
            if identity:
                company_name = proposed_name
                valid_sources.append(identity)
        audience = [value for value in dedupe_strings(extraction.target_audience) if keep("target_audience", value)]
        products = [
            value for value in dedupe_strings(extraction.products_and_services) if keep("products_and_services", value)
        ]

        members: list[TeamMember] = []
        affiliations = dedupe_strings([company_name or "", domain.split(".")[0]])
        for member in extraction.team_members:
            try:
                member_key = _canonical_url(member.source_url, domain)
            except ValueError:
                continue
            page = page_by_key.get(member_key)
            name = _normalized_for_match(member.name)
            matching = [
                source
                for source in candidates.get(("team_members", name), [])
                if _canonical_url(source.source_url, domain) == member_key
            ]
            if page is None or not matching:
                continue
            role = (member.role or "").strip()
            affiliated_sources = []
            role_attributed = False
            for source in matching:
                affiliated, attributed_role = _leadership_support(source.supporting_quote, name, role, affiliations)
                if affiliated:
                    affiliated_sources.append(source)
                    role_attributed |= attributed_role
            if not affiliated_sources:
                continue
            members.append(
                TeamMember(
                    name=member.name.strip(),
                    role=role if role_attributed else None,
                    linkedin_url=_linked_profile(page, member.name, member.linkedin_url),
                    source_url=affiliated_sources[0].source_url,
                )
            )
            valid_sources.extend(affiliated_sources)

        for page in crawl.successful_pages:
            if not page.extracted:
                continue
            bios = extract_official_bios(page.html, page.extracted.url)
            for company in affiliations:
                bios.extend(extract_affiliated_bios(page.extracted.text, page.extracted.url, company))
            for bio in bios:
                if not contains_phrase(page.extracted.text, bio.quote):
                    continue
                match = next(
                    (
                        index
                        for index, member in enumerate(members)
                        if _normalized_for_match(member.name) == _normalized_for_match(bio.name)
                    ),
                    None,
                )
                if match is None:
                    members.append(
                        TeamMember(
                            name=bio.name, role=bio.role, linkedin_url=bio.linkedin_url, source_url=page.extracted.url
                        )
                    )
                elif not members[match].linkedin_url and bio.linkedin_url:
                    members[match] = members[match].model_copy(update={"linkedin_url": bio.linkedin_url})
                else:
                    continue
                valid_sources.append(
                    Evidence(
                        field_name="team_members",
                        extracted_value=bio.name,
                        supporting_quote=bio.quote,
                        source_url=page.extracted.url,
                    )
                )
                if bio.linkedin_url:
                    valid_sources.append(
                        Evidence(
                            field_name="linkedin_url",
                            extracted_value=bio.linkedin_url,
                            supporting_quote=bio.quote,
                            source_url=page.extracted.url,
                        )
                    )

        return _SanitizedLLM(company_name, overview or None, audience, products, members, valid_sources, errors)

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
        for index, member in enumerate(members):
            if member.linkedin_url:
                continue
            matching = {
                profile: hint
                for hint in hints
                if contains_phrase(hint.title, member.name) and (profile := normalize_linkedin_profile(hint.url))
            }
            if len(matching) != 1:
                continue
            profile, hint = next(iter(matching.items()))
            updated[index] = member.model_copy(update={"linkedin_url": profile})
            evidence.append(
                Evidence(
                    field_name="team_members",
                    extracted_value=f"{member.name}: {profile}",
                    source_url=profile,
                    supporting_quote=f"{hint.title}\n{hint.snippet}".strip()[:1000],
                    source_type="search",
                )
            )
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
        for page in crawl.pages:
            if page.html:
                source_url = page.extracted.url if page.extracted else page.final_url or page.url
                email_items.extend(extract_email_evidence(page.html, source_url))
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
                    if self.settings.enable_search and self.search_client:
                        missing_profiles = [index for index, member in enumerate(members) if not member.linkedin_url]
                        for index in missing_profiles[:3]:
                            member = members[index]
                            try:
                                hints = await self.search_client.search_leadership(
                                    company_name or domain.split(".")[0], domain, person=member.name
                                )
                                updated, search_sources = self._apply_search_hints([member], hints)
                                members[index] = updated[0]
                                sources.extend(search_sources)
                            except SearchError as exc:
                                errors.append(f"Search enrichment failed: {exc}")
                except LLMExtractionError as exc:
                    if exc.usage is not None:
                        usage = exc.usage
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
        if crawl.pages_succeeded == 0 and not contact_emails:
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
