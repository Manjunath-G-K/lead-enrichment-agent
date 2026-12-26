import urllib.robotparser
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from app.config import Settings
from app.crawler import ROUTED_REDIRECT_HEADER, Crawler, CrawlResult, PageCapture, PlaywrightError, RobotsPolicy


class FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status


async def test_bounded_frontier_discovers_a_nested_leadership_page() -> None:
    crawler = Crawler(Settings(max_pages_per_domain=3))
    home = PageCapture(
        "https://example.org/",
        html='<a href="/company">Company</a><a href="/jp/company">Company</a><a href="/pricing">Pricing</a>',
    )
    result = CrawlResult("example.org", homepage_url=home.url, pages=[home])
    fetch = AsyncMock(
        side_effect=[
            PageCapture("https://example.org/company", html='<h1>About</h1><a href="/company/team">Leadership</a>'),
            PageCapture("https://example.org/company/team", html='<h1>Our leadership</h1><a href="/extra">More</a>'),
        ]
    )
    await crawler._crawl_discovered(result, home, fetch)
    assert [page.url for page in result.pages] == [
        home.url,
        "https://example.org/company",
        "https://example.org/company/team",
    ]
    assert fetch.await_count == 2


class FakePage:
    def __init__(self, *, response: FakeResponse | None = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls = 0
        self.url = "https://example.org/"

    async def goto(self, url: str, **_: object) -> FakeResponse:
        self.calls += 1
        if self.error:
            raise self.error
        self.url = url
        return self.response or FakeResponse(200)

    async def wait_for_load_state(self, *_: object, **__: object) -> None:
        return None

    async def wait_for_function(self, *_: object, **__: object) -> None:
        return None

    async def content(self) -> str:
        return "<main><h1>Example</h1><p>Useful content for teams.</p></main>"


@pytest.mark.asyncio
async def test_crawler_timeout_is_bounded_and_reported() -> None:
    crawler = Crawler(Settings(max_retries=1, navigation_timeout_ms=1000))
    page = FakePage(error=TimeoutError("navigation timeout"))
    result = await crawler.fetch_page(page, "https://example.org/", "example.org", RobotsPolicy("SignalForge"))
    assert result.error is not None
    assert "timeout" in result.error.lower()
    assert page.calls == 2


@pytest.mark.asyncio
async def test_crawler_404_is_reported_without_retrying() -> None:
    crawler = Crawler(Settings(max_retries=2, navigation_timeout_ms=1000))
    page = FakePage(response=FakeResponse(404))
    result = await crawler.fetch_page(page, "https://example.org/missing", "example.org", RobotsPolicy("SignalForge"))
    assert result.status_code == 404
    assert result.error == "HTTP 404"
    assert page.calls == 1


@pytest.fixture
def public_dns(monkeypatch):
    resolved = []

    def resolve(host):
        resolved.append(host)
        return host != "restricted.example.org"

    monkeypatch.setattr("app.crawler.resolves_to_public_host", resolve)
    return resolved


@pytest.mark.parametrize(
    ("location", "error"),
    [
        ("https://restricted.example.org/info", "destination is not public"),
        ("https://different.org/info", "outside company domain"),
        ("http://example.org/info", "HTTPS to HTTP"),
        ("https://example.org:9443/info", "nonstandard"),
        ("/private", "robots.txt"),
        ("/", "redirect loop"),
    ],
)
async def test_http_redirect_rejected_before_second_request(public_dns, location, error) -> None:
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": location})

    parser = urllib.robotparser.RobotFileParser()
    parser.parse(["User-agent: *", "Disallow: /private"])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await Crawler(Settings())._fetch_http_page(
            client, "https://example.org/", "example.org", RobotsPolicy("SignalForge", parser)
        )
    assert error in (result.error or "")
    assert seen == ["https://example.org/"]


async def test_http_redirect_retains_attempted_and_final_urls(public_dns) -> None:
    def handler(request):
        if request.url.host == "example.org":
            return httpx.Response(302, headers={"Location": "https://www.example.org/about"})
        return httpx.Response(200, text="<main>Company information</main>", headers={"Content-Type": "text/html"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await Crawler(Settings())._fetch_http_page(
            client, "https://example.org/", "example.org", RobotsPolicy("SignalForge")
        )
    assert public_dns == ["example.org", "www.example.org"]
    assert result.url == "https://example.org/"
    assert result.final_url == "https://www.example.org/about"
    assert "Company information" in result.html


async def test_http_retry_reports_last_transport_error(public_dns, monkeypatch) -> None:
    monkeypatch.setattr("app.crawler.asyncio.sleep", AsyncMock())
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        raise httpx.ReadTimeout("final request timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await Crawler(Settings(max_retries=1))._fetch_http_page(
            client, "https://example.org/", "example.org", RobotsPolicy("SignalForge")
        )
    assert result.error == "ReadTimeout: final request timed out"
    assert result.status_code is None
    assert calls == 2


@pytest.mark.parametrize("navigation", [True, False])
async def test_browser_route_fetch_never_autofollows_redirects(public_dns, navigation) -> None:
    upstream = SimpleNamespace(status=302, headers={"location": "/about"}, dispose=AsyncMock())
    route = SimpleNamespace(
        request=SimpleNamespace(url="https://example.org/", is_navigation_request=lambda: navigation),
        fetch=AsyncMock(return_value=upstream),
        fulfill=AsyncMock(),
        abort=AsyncMock(),
    )
    crawler = Crawler(Settings())
    await crawler._route_guard_for_domain(route, "example.org", RobotsPolicy("SignalForge"))
    route.fetch.assert_awaited_once_with(max_redirects=0, timeout=crawler.settings.navigation_timeout_ms)
    upstream.dispose.assert_awaited_once()
    if navigation:
        route.fulfill.assert_awaited_once_with(status=200, headers={ROUTED_REDIRECT_HEADER: "/about"}, body="")
        route.abort.assert_not_awaited()
    else:
        route.abort.assert_awaited_once_with("blockedbyclient")
        route.fulfill.assert_not_awaited()


async def test_browser_crawl_rejects_off_domain_navigation_target() -> None:
    response = FakeResponse(200)
    response.headers = {ROUTED_REDIRECT_HEADER: "https://different.org/about"}
    page = FakePage(response=response)
    result = await Crawler(Settings()).fetch_page(page, "https://example.org/", "example.org")
    assert result.error == "unsafe redirect outside company domain"
    assert page.calls == 1


async def test_browser_route_can_finish_when_context_closes_before_disposal(public_dns) -> None:
    upstream = SimpleNamespace(
        status=200,
        headers={},
        dispose=AsyncMock(
            side_effect=PlaywrightError("APIResponse.dispose: Target page, context or browser has been closed")
        ),
    )
    route = SimpleNamespace(
        request=SimpleNamespace(url="https://example.org/", is_navigation_request=lambda: False),
        fetch=AsyncMock(return_value=upstream),
        fulfill=AsyncMock(),
    )
    await Crawler(Settings())._route_guard_for_domain(route, "example.org", RobotsPolicy("SignalForge"))
    route.fulfill.assert_awaited_once_with(response=upstream)
    upstream.dispose.assert_awaited_once()


async def test_failed_browser_navigation_does_not_reuse_a_tab() -> None:
    first_tab = FakePage(error=RuntimeError("navigation interrupted"))
    second_tab = FakePage()
    for tab in (first_tab, second_tab):
        tab.is_closed = lambda: False
        tab.close = AsyncMock()
    context = SimpleNamespace(new_page=AsyncMock(side_effect=[first_tab, second_tab]))
    crawler = Crawler(Settings(max_retries=0))
    robots = RobotsPolicy("SignalForge")

    first = await crawler._fetch_in_new_page(context, "https://example.org/pricing", "example.org", robots)
    second = await crawler._fetch_in_new_page(context, "https://example.org/about", "example.org", robots)

    assert first.error and "navigation interrupted" in first.error
    assert second.error is None
    assert second.final_url == "https://example.org/about"
    first_tab.close.assert_awaited_once()
    second_tab.close.assert_awaited_once()


def test_extract_failure_is_page_local(monkeypatch) -> None:
    def extract(*args, **kwargs):
        raise ValueError("parse failure")

    monkeypatch.setattr("app.crawler.extract_content", extract)
    capture = Crawler(Settings())._extract_capture(PageCapture("https://example.org/", 200, html="<main>About</main>"))
    assert capture.error == "Content extraction failed: ValueError"
    assert not capture.succeeded
