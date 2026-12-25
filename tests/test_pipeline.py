from dataclasses import dataclass

import pytest

from app.config import Settings
from app.content_extractor import ExtractedPage
from app.cost_tracker import UsageRecord
from app.crawler import CrawlResult, PageCapture
from app.enrichment import EnrichmentPipeline
from app.llm_client import LLMExtractionError, LLMResult
from app.schemas import Evidence, LLMExtraction


def _crawl(domain: str, *, good: bool = True) -> CrawlResult:
    result = CrawlResult(domain=domain, homepage_url=f"https://{domain}/", pages_discovered=1)
    if good:
        html = "<main><h1>Example</h1><p>Example builds tools for developers.</p><p>sales@example.org</p></main>"
        extracted = ExtractedPage(
            url=f"https://{domain}/",
            title="Example",
            text="Example builds tools for developers.\nsales@example.org",
            headings=["Example"],
            characters=60,
            words=8,
            method="test",
            content_hash="abc",
        )
        result.pages.append(PageCapture(url=extracted.url, status_code=200, html=html, extracted=extracted))
    else:
        result.pages.append(PageCapture(url=f"https://{domain}/", status_code=503, error="HTTP 503"))
        result.errors.append("Homepage failed: HTTP 503")
    return result


@dataclass
class FakeCrawler:
    outcomes: dict[str, CrawlResult]

    async def crawl(self, domain: str) -> CrawlResult:
        if domain == "broken.example.org":
            raise RuntimeError("simulated crawler failure")
        return self.outcomes[domain]


class FakeLLM:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def extract(self, domain: str, context: str) -> LLMResult:
        if self.fail:
            raise LLMExtractionError("malformed response after retry")
        source = f"https://{domain}/"
        extraction = LLMExtraction(
            company_name="Example",
            company_overview="Example builds tools for developers. It serves engineering teams.",
            target_audience=["developers"],
            products_and_services=["developer tools"],
            team_members=[],
            sources=[
                Evidence(
                    field_name="company_overview",
                    extracted_value="Example builds tools",
                    source_url=source,
                    supporting_quote="Example builds tools for developers.",
                ),
                Evidence(
                    field_name="target_audience",
                    extracted_value="developers",
                    source_url=source,
                    supporting_quote="developers",
                ),
                Evidence(
                    field_name="products_and_services",
                    extracted_value="developer tools",
                    source_url=source,
                    supporting_quote="Example builds tools for developers.",
                ),
            ],
        )
        return LLMResult(extraction, UsageRecord("test-model", 10, 20, None))


@pytest.mark.asyncio
async def test_partial_pipeline_execution_keeps_deterministic_email() -> None:
    crawler = FakeCrawler({"example.org": _crawl("example.org")})
    pipeline = EnrichmentPipeline(Settings(), crawler=crawler, llm_client=FakeLLM(fail=True))
    result = await pipeline.process_domain("example.org")
    assert result.processing_status == "partial"
    assert result.contact_emails == ["sales@example.org"]
    assert result.company_name is None


@pytest.mark.asyncio
async def test_one_failing_domain_does_not_stop_other_domains() -> None:
    crawler = FakeCrawler({"example.org": _crawl("example.org"), "second.example.org": _crawl("second.example.org")})
    pipeline = EnrichmentPipeline(Settings(max_concurrent_domains=2), crawler=crawler)
    results = await pipeline.process_many(["example.org", "broken.example.org", "second.example.org"], use_llm=False)
    assert [result.domain for result in results] == ["example.org", "broken.example.org", "second.example.org"]
    assert results[0].processing_status == "partial"
    assert results[1].processing_status == "failed"
    assert results[2].processing_status == "partial"


@pytest.mark.asyncio
async def test_invalid_domain_isolated_without_crashing_batch() -> None:
    pipeline = EnrichmentPipeline(Settings(), crawler=FakeCrawler({}))
    results = await pipeline.process_many(["", "example.org"], use_llm=False)
    assert results[0].processing_status == "failed"
    assert results[0].domain == "invalid-domain"
    assert results[1].processing_status == "failed"


@pytest.mark.asyncio
async def test_llm_evidence_is_kept_only_when_quote_is_traceable() -> None:
    crawler = FakeCrawler({"example.org": _crawl("example.org")})
    pipeline = EnrichmentPipeline(Settings(), crawler=crawler, llm_client=FakeLLM())
    result = await pipeline.process_domain("example.org")
    assert result.company_name is None  # Fake LLM supplied no company_name evidence.
    assert result.company_overview is not None
    assert any(source.field_name == "company_overview" for source in result.sources)
