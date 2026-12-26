import httpx
from app.enrichment import EnrichmentPipeline
from app.schemas import TeamMember
from app.search_client import SearchHint, TavilySearchClient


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


def test_search_does_not_choose_between_ambiguous_profiles() -> None:
    member = TeamMember(name="Jane Doe", role="CEO", source_url="https://example.org/team")
    updated, evidence = EnrichmentPipeline._apply_search_hints(
        [member],
        [
            SearchHint("Jane Doe | LinkedIn", f"https://www.linkedin.com/in/{slug}", "CEO of Example")
            for slug in ("jane-doe", "jane-doe-2")
        ],
    )
    assert updated == [member]
    assert evidence == []


async def test_search_ignores_partial_company_matches_and_non_profile_urls(monkeypatch) -> None:
    def handler(request):
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Jane Doe", "url": "https://linkedin.com/in/jane-doe/", "content": "CEO of Acme Systems"},
                    {"title": "Jon Doe", "url": "https://linkedin.com/in/jon-doe", "content": "CEO of Acme Products"},
                    {"title": "Acme Systems", "url": "https://linkedin.com/company/acme", "content": "Company page"},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.search_client.httpx.AsyncClient", lambda **kwargs: client)
    hints = await TavilySearchClient("fixture-key").search_leadership("Acme Systems", "example.org")
    assert [hint.url for hint in hints] == ["https://www.linkedin.com/in/jane-doe"]
