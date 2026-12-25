from app.confidence import calculate_confidence
from app.schemas import Evidence


def test_confidence_rewards_supported_claims_and_healthy_crawl() -> None:
    evidence = [
        Evidence(
            field_name="company_overview",
            extracted_value="Example overview",
            source_url="https://example.org/about",
            supporting_quote="Example builds tools for teams.",
        ),
        Evidence(
            field_name="target_audience",
            extracted_value="developers",
            source_url="https://example.org/product",
            supporting_quote="Built for developers.",
        ),
        Evidence(
            field_name="contact_emails",
            extracted_value="hello@example.org",
            source_url="https://example.org/contact",
            supporting_quote="hello@example.org",
        ),
    ]
    result = calculate_confidence(
        company_overview="Example builds tools for developers. It serves teams.",
        target_audience=["developers"],
        products_and_services=["platform"],
        contact_emails=["hello@example.org"],
        team_members=[],
        sources=evidence,
        pages_attempted=3,
        pages_succeeded=3,
        pages_failed=0,
        errors=[],
    )
    assert 0 < result.score <= 1
    assert "supported" in result.reason


def test_confidence_is_low_for_no_pages_and_missing_information() -> None:
    result = calculate_confidence(
        company_overview=None,
        target_audience=[],
        products_and_services=[],
        contact_emails=[],
        team_members=[],
        sources=[],
        pages_attempted=0,
        pages_succeeded=0,
        pages_failed=0,
        errors=["HTTP 403"],
    )
    assert result.score == 0
    assert "no major fields" in result.reason
