from dataclasses import dataclass

import pytest
from app.config import Settings
from app.content_extractor import ExtractedPage
from app.cost_tracker import UsageRecord
from app.crawler import CrawlResult, PageCapture
from app.enrichment import EnrichmentPipeline
from app.llm_client import LLMExtractionError, LLMResult
from app.schemas import Evidence, LLMExtraction, LLMTeamMember

OVERVIEW = "Example builds tools for developers. It serves engineering teams."


def _crawl(domain: str, *, good: bool = True) -> CrawlResult:
    result = CrawlResult(domain=domain, homepage_url=f"https://{domain}/", pages_discovered=1)
    if good:
        html = f"<main><h1>Example</h1><p>{OVERVIEW}</p><p>sales@example.org</p></main>"
        extracted = ExtractedPage(
            url=f"https://{domain}/",
            title="Example",
            text=f"{OVERVIEW}\nsales@example.org",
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
            company_overview=OVERVIEW,
            target_audience=["developers"],
            products_and_services=["developer tools"],
            team_members=[],
            sources=[
                Evidence(
                    field_name="company_overview",
                    extracted_value=OVERVIEW,
                    source_url=source,
                    supporting_quote=OVERVIEW,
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


async def test_emails_survive_when_a_fetched_page_has_no_cleaned_text() -> None:
    crawl = _crawl("example.org")
    crawl.pages = [
        PageCapture(
            "https://example.org/",
            200,
            html='<footer><a href="mailto:sales@example.org">Email</a></footer>',
            error="empty extracted content",
            final_url="https://www.example.org/contact",
        )
    ]
    result = await EnrichmentPipeline(Settings(), crawler=FakeCrawler({crawl.domain: crawl})).process_domain(
        crawl.domain, use_llm=False
    )
    assert result.processing_status == "partial"
    assert result.crawl_metadata.pages_succeeded == 0
    assert result.contact_emails == ["sales@example.org"]
    assert result.sources[0].source_url == "https://www.example.org/contact"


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
    assert result.company_overview == OVERVIEW
    assert result.target_audience == ["developers"]
    assert result.products_and_services == []
    assert all(source.field_name != "products_and_services" for source in result.sources)
    assert any(source.field_name == "company_overview" for source in result.sources)


async def test_evidence_must_support_the_exact_claim_and_source_url() -> None:
    class UnsupportedLLM(FakeLLM):
        def extract(self, domain: str, context: str) -> LLMResult:
            result = super().extract(domain, context)
            result.extraction.company_overview = "Example builds tools for developers. It has 500 employees."
            result.extraction.company_name = "Example"
            result.extraction.sources.append(
                Evidence(
                    field_name="company_name",
                    extracted_value="Example",
                    source_url=f"https://www.{domain}/",
                    supporting_quote=OVERVIEW,
                )
            )
            return result

    crawler = FakeCrawler({"example.org": _crawl("example.org")})
    result = await EnrichmentPipeline(Settings(), crawler=crawler, llm_client=UnsupportedLLM()).process_domain(
        "example.org"
    )
    assert result.company_overview is None
    assert result.company_name is None
    assert {source.field_name for source in result.sources} == {"contact_emails", "target_audience"}


@pytest.mark.parametrize(
    ("declared_name", "source_path", "accepted"),
    [
        ("Example", "/about", True),
        ("Exam", "/about", False),
        ("Example", "/customers/story", False),
    ],
)
async def test_verified_brand_self_description_can_support_the_name(
    declared_name: str, source_path: str, accepted: bool
) -> None:
    overview = "Example is an orchestration platform. It helps engineers automate deployments."
    crawl = _crawl("example.org")
    page = crawl.pages[0].extracted
    page.url = f"https://example.org{source_path}"
    page.text = overview

    class IdentityLLM(FakeLLM):
        def extract(self, domain: str, context: str) -> LLMResult:
            llm = super().extract(domain, context)
            llm.extraction.company_name = declared_name
            llm.extraction.company_overview = overview
            llm.extraction.sources = [
                Evidence(
                    field_name="company_overview",
                    extracted_value=overview,
                    source_url=page.url,
                    supporting_quote=overview,
                )
            ]
            return llm

    pipeline = EnrichmentPipeline(Settings(), crawler=FakeCrawler({crawl.domain: crawl}), llm_client=IdentityLLM())
    output = await pipeline.process_domain(crawl.domain)
    assert output.company_overview == overview
    assert output.company_name == ("Example" if accepted else None)
    assert any(item.field_name == "company_name" for item in output.sources) == accepted


@pytest.mark.parametrize("extra_fragment", [False, True])
async def test_overview_requires_two_independently_sourced_sentences(extra_fragment: bool) -> None:
    first = "Example builds tools for developers."
    second = "It serves engineering teams."
    crawl = _crawl("example.org")
    crawl.pages[0].extracted.text = first
    other_url = "https://example.org/about"
    other = ExtractedPage(other_url, "About", second, [], len(second), 4, "test", "other")
    crawl.pages.append(PageCapture(other_url, 200, html=f"<p>{second}</p>", extracted=other))

    class SplitOverviewLLM(FakeLLM):
        def extract(self, domain: str, context: str) -> LLMResult:
            result = super().extract(domain, context)
            result.extraction.company_overview = OVERVIEW + (" Extra fragment" if extra_fragment else "")
            result.extraction.sources = [
                Evidence(
                    field_name="company_overview",
                    extracted_value=first,
                    supporting_quote=first,
                    source_url=crawl.homepage_url,
                ),
                Evidence(
                    field_name="company_overview", extracted_value=second, supporting_quote=second, source_url=other_url
                ),
                *[source for source in result.extraction.sources if source.field_name == "target_audience"],
            ]
            return result

    pipeline = EnrichmentPipeline(Settings(), crawler=FakeCrawler({crawl.domain: crawl}), llm_client=SplitOverviewLLM())
    result = await pipeline.process_domain(crawl.domain)
    assert result.company_overview == (None if extra_fragment else OVERVIEW)
    assert result.target_audience == ["developers"]
    overview_sources = [source for source in result.sources if source.field_name == "company_overview"]
    assert [source.source_url for source in overview_sources] == (
        [] if extra_fragment else [crawl.homepage_url, other_url]
    )


@pytest.mark.parametrize("link_label", ["Jane Doe on LinkedIn", "Pat Other on LinkedIn"])
async def test_member_role_and_linkedin_need_person_specific_evidence(link_label: str) -> None:
    class LeadershipLLM(FakeLLM):
        def extract(self, domain: str, context: str) -> LLMResult:
            result = super().extract(domain, context)
            url = f"https://{domain}/"
            result.extraction.team_members = [
                LLMTeamMember(name="Jane Doe", role="CEO", linkedin_url=linkedin, source_url=url),
                LLMTeamMember(name="Pat Other", role="CEO", source_url=url),
            ]
            result.extraction.sources.append(
                Evidence(
                    field_name="team_members",
                    extracted_value="Jane Doe",
                    source_url=url,
                    supporting_quote="Jane Doe founded Example.\nPat Other is CEO.",
                )
            )
            result.extraction.sources.append(
                Evidence(
                    field_name="team_members",
                    extracted_value="Pat Other",
                    source_url=url,
                    supporting_quote="Pat Other is CEO of CustomerCo.",
                )
            )
            return result

    linkedin = "https://www.linkedin.com/in/jane-doe"
    crawl = _crawl("example.org")
    crawl.pages[0].extracted.text += "\nJane Doe founded Example.\nPat Other is CEO.\nPat Other is CEO of CustomerCo."
    crawl.pages[0].html += f'<a href="{linkedin}/?trk=profile">{link_label}</a>'
    pipeline = EnrichmentPipeline(Settings(), crawler=FakeCrawler({crawl.domain: crawl}), llm_client=LeadershipLLM())
    result = await pipeline.process_domain(crawl.domain)
    assert [member.name for member in result.team_members] == ["Jane Doe"]
    assert all(source.extracted_value != "Pat Other" for source in result.sources)
    assert result.team_members[0].role is None
    assert result.team_members[0].linkedin_url == (linkedin if link_label.startswith("Jane") else None)
