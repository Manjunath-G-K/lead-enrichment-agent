from app.enrichment import EnrichmentPipeline
from app.search_client import SearchHint
from app.schemas import TeamMember


def test_search_hint_only_enriches_first_party_supported_member() -> None:
    member = TeamMember(
        name="Jane Doe",
        role="Chief Executive Officer",
        source_url="https://example.org/team",
    )
    updated, evidence = EnrichmentPipeline._apply_search_hints(
        [member],
        [
            SearchHint(
                title="Example leadership - Jane Doe | LinkedIn",
                url="https://www.linkedin.com/in/jane-doe",
                snippet="Jane Doe leads Example.",
            )
        ],
    )
    assert updated[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"
    assert evidence[0].source_type == "search"
    assert evidence[0].field_name == "team_members"


def test_search_hint_does_not_create_an_unverified_person() -> None:
    updated, evidence = EnrichmentPipeline._apply_search_hints(
        [],
        [
            SearchHint(
                title="Unknown person | LinkedIn",
                url="https://www.linkedin.com/in/unknown",
                snippet="Unknown person",
            )
        ],
    )
    assert updated == []
    assert evidence == []
