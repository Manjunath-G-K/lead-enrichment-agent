import pytest
from app.schemas import CompanyEnrichment, CrawlMetadata, Evidence, LLMExtraction, TeamMember, UsageMetadata
from pydantic import ValidationError


def _metadata() -> tuple[CrawlMetadata, UsageMetadata]:
    return (
        CrawlMetadata(
            pages_discovered=2,
            pages_attempted=2,
            pages_succeeded=2,
            pages_failed=0,
            total_characters_extracted=800,
            crawl_duration_seconds=0.2,
        ),
        UsageMetadata(),
    )


def test_company_schema_requires_two_sentence_overview() -> None:
    crawl, usage = _metadata()
    with pytest.raises(ValidationError):
        CompanyEnrichment(
            domain="example.org",
            company_overview="Only one sentence.",
            confidence_score=0.4,
            confidence_reason="Evidence is partial.",
            processing_status="partial",
            crawl_metadata=crawl,
            usage_metadata=usage,
        )


def test_company_schema_accepts_missing_information() -> None:
    crawl, usage = _metadata()
    record = CompanyEnrichment(
        domain="example.org",
        company_name=None,
        company_overview=None,
        confidence_score=0,
        confidence_reason="No supported claims.",
        processing_status="failed",
        errors=["HTTP 404"],
        crawl_metadata=crawl,
        usage_metadata=usage,
    )
    assert record.target_audience == []
    assert record.contact_emails == []


def test_llm_schema_rejects_unexpected_fields() -> None:
    with pytest.raises(ValidationError):
        LLMExtraction.model_validate({"company_name": "Example", "confidence_score": 0.9})


def test_evidence_requires_public_http_source() -> None:
    with pytest.raises(ValidationError):
        Evidence(
            field_name="company_name",
            extracted_value="Example",
            source_url="file:///tmp/page",
            supporting_quote="Example",
        )


def test_company_schema_rejects_malformed_email() -> None:
    crawl, usage = _metadata()
    with pytest.raises(ValidationError):
        CompanyEnrichment(
            domain="example.org",
            contact_emails=["not-an-email"],
            confidence_score=0.1,
            confidence_reason="Email is malformed.",
            processing_status="partial",
            crawl_metadata=crawl,
            usage_metadata=usage,
        )


@pytest.mark.parametrize(
    "url",
    [
        "https://another.org/linkedin.com/in/jane-doe",
        "https://www.linkedin.com/company/example",
        "https://linkedin.com/in/",
        "https://www.linkedin.com:8080/in/jane-doe",
        "https://www.linkedin.com/in/jane-doe/details",
    ],
)
def test_team_member_requires_an_exact_linkedin_profile_url(url: str) -> None:
    with pytest.raises(ValidationError):
        TeamMember(name="Jane Doe", linkedin_url=url, source_url="https://example.org/team")


def test_linkedin_profile_is_canonicalized() -> None:
    member = TeamMember(
        name="Jane Doe",
        linkedin_url="http://linkedin.com/in/jane-doe/?trk=share#contact",
        source_url="https://example.org/team",
    )
    assert member.linkedin_url == "https://www.linkedin.com/in/jane-doe"
