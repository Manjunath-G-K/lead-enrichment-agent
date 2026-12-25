import pytest

from app.config import Settings
from app.crawler import Crawler, RobotsPolicy


class FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status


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
