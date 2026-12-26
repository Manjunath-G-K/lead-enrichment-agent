"""Bounded Playwright crawler with safe navigation and HTTP fallback."""

from __future__ import annotations

import asyncio
import codecs
import logging
import time
import urllib.robotparser
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import Settings
from .content_extractor import ExtractedPage, extract_content
from .discovery import LinkCandidate, discover_internal_links, page_topic, unlocalized_equivalent
from .logger import log_event
from .utils import (
    InvalidDomainError,
    UnsafeUrlError,
    is_same_domain_or_subdomain,
    normalize_domain,
    normalize_url,
    resolves_to_public_host,
)

REDIRECT_STATUSES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 3
ROUTED_REDIRECT_HEADER = "x-signalforge-navigation-redirect"

try:  # Playwright is a declared dependency but import lazily for crawl-only tests.
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import async_playwright
except ImportError:  # pragma: no cover - exercised in environments without dependencies
    async_playwright = None  # type: ignore[assignment]
    PlaywrightError = RuntimeError  # type: ignore[misc,assignment]


@dataclass(slots=True)
class PageCapture:
    """The raw and extracted outcome for one attempted URL."""

    url: str
    status_code: int | None = None
    html: str = ""
    extracted: ExtractedPage | None = None
    error: str | None = None
    final_url: str | None = None
    transport_failure: bool = False

    @property
    def succeeded(self) -> bool:
        return self.error is None and self.extracted is not None and bool(self.extracted.text)


@dataclass(slots=True)
class CrawlResult:
    """Measured per-domain crawl result."""

    domain: str
    homepage_url: str
    pages_discovered: int = 0
    pages: list[PageCapture] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    browser_used: bool = False

    @property
    def pages_attempted(self) -> int:
        return len(self.pages)

    @property
    def pages_succeeded(self) -> int:
        return sum(page.succeeded for page in self.pages)

    @property
    def pages_failed(self) -> int:
        return self.pages_attempted - self.pages_succeeded

    @property
    def total_characters_extracted(self) -> int:
        return sum(page.extracted.characters for page in self.pages if page.succeeded and page.extracted)

    @property
    def successful_pages(self) -> list[PageCapture]:
        return [page for page in self.pages if page.succeeded]


class RobotsPolicy:
    """Best-effort robots.txt policy; unavailable robots files fail open."""

    def __init__(
        self,
        user_agent: str,
        parser: urllib.robotparser.RobotFileParser | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.parser = parser
        self.logger = logger or logging.getLogger(__name__)

    async def can_fetch(self, url: str) -> bool:
        if self.parser is None:
            return True
        try:
            return self.parser.can_fetch(self.user_agent, url)
        except Exception as exc:
            log_event(
                self.logger,
                logging.DEBUG,
                "robots.txt policy check failed open",
                url=url,
                error=str(exc)[:160],
            )
            return True

    @classmethod
    async def load(cls, domain: str, settings: Settings, logger: logging.Logger) -> RobotsPolicy:
        robots_url = f"https://{domain}/robots.txt"
        parser = urllib.robotparser.RobotFileParser(robots_url)
        try:
            await _check_destination(robots_url, domain)
            async with httpx.AsyncClient(
                headers={"User-Agent": settings.user_agent},
                timeout=settings.robots_timeout_seconds,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                async with client.stream("GET", robots_url) as response:
                    if response.status_code == 200:
                        parser.parse((await _read_text(response, 500_000)).splitlines())
                        return cls(settings.user_agent, parser, logger)
            log_event(
                logger,
                logging.DEBUG,
                "robots.txt unavailable; continuing",
                domain=domain,
                status=response.status_code,
            )
        except Exception as exc:
            log_event(
                logger,
                logging.DEBUG,
                "robots.txt request failed; continuing",
                domain=domain,
                error=str(exc)[:200],
            )
        return cls(settings.user_agent, logger=logger)


def _is_retryable_exception(exc: Exception) -> bool:
    message = str(exc).lower()
    name = type(exc).__name__.lower()
    return any(
        marker in message or marker in name
        for marker in ("timeout", "timedout", "connection", "err_network_changed", "err_name_not_resolved")
    )


def _status_error(status_code: int | None) -> str | None:
    if status_code is None or 200 <= status_code < 300:
        return None
    return f"HTTP {status_code}"


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code in {408, 425, 429} or (status_code is not None and status_code >= 500)


async def _check_destination(url: str, root_domain: str | None, robots: RobotsPolicy | None = None) -> None:
    parsed = urlsplit(normalize_url(url))
    host = parsed.hostname or ""
    if root_domain and not is_same_domain_or_subdomain(host, root_domain):
        raise UnsafeUrlError("navigation left the company domain")
    if parsed.port is not None:
        raise UnsafeUrlError("destination uses a nonstandard HTTP(S) port")
    if not await asyncio.to_thread(resolves_to_public_host, host):
        raise UnsafeUrlError("DNS resolution failed or destination is not public")
    if robots is not None and not await robots.can_fetch(url):
        raise UnsafeUrlError("blocked by robots.txt")


def _redirect_target(current: str, location: str, root_domain: str) -> str:
    destination = normalize_url(location, base_url=current)
    if not is_same_domain_or_subdomain(urlsplit(destination).hostname or "", root_domain):
        raise UnsafeUrlError("unsafe redirect outside company domain")
    if current.startswith("https:") and destination.startswith("http:"):
        raise UnsafeUrlError("unsafe redirect from HTTPS to HTTP")
    return destination


async def _read_text(response: httpx.Response, limit: int) -> str:
    decoder = codecs.getincrementaldecoder(response.encoding or "utf-8")(errors="replace")
    chunks: list[str] = []
    remaining = limit
    async for chunk in response.aiter_bytes(chunk_size=8192):
        decoded = decoder.decode(chunk)
        chunks.append(decoded[:remaining])
        remaining -= len(decoded)
        if remaining <= 0:
            return "".join(chunks)
    chunks.append(decoder.decode(b"", final=True)[:remaining])
    return "".join(chunks)


class Crawler:
    """Sequential per-domain crawler with bounded page count and retries."""

    def __init__(self, settings: Settings, *, logger: logging.Logger | None = None) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)

    async def _route_guard_for_domain(self, route: Any, root_domain: str, robots: RobotsPolicy) -> None:
        """Fetch one hop and let the crawler explicitly navigate approved redirects."""
        request = route.request
        navigation = request.is_navigation_request()
        try:
            await _check_destination(request.url, root_domain if navigation else None, robots if navigation else None)
        except ValueError:
            await route.abort("blockedbyclient")
            return
        try:
            response = await route.fetch(max_redirects=0, timeout=self.settings.navigation_timeout_ms)
        except Exception as exc:
            await route.abort("timedout" if _is_retryable_exception(exc) else "failed")
            return
        try:
            location = response.headers.get("location")
            if response.status in REDIRECT_STATUSES and location:
                if navigation:
                    # A 3xx here would let Chromium follow the hop outside this route handler.
                    await route.fulfill(status=200, headers={ROUTED_REDIRECT_HEADER: location}, body="")
                else:
                    await route.abort("blockedbyclient")
            elif ROUTED_REDIRECT_HEADER in response.headers:
                await route.abort("blockedbyclient")
            else:
                await route.fulfill(response=response)
        finally:
            try:
                await response.dispose()
            except PlaywrightError as exc:
                if "Target page, context or browser has been closed" not in str(exc):
                    raise

    async def fetch_page(
        self,
        page: Any,
        url: str,
        root_domain: str,
        robots: RobotsPolicy | None = None,
    ) -> PageCapture:
        """Navigate to one URL, returning an error capture instead of raising."""

        try:
            normalized = normalize_url(url)
            parsed = urlsplit(normalized)
            if not is_same_domain_or_subdomain(parsed.hostname or "", root_domain):
                raise UnsafeUrlError("navigation left the company domain")
        except (ValueError, UnsafeUrlError) as exc:
            return PageCapture(url=url, error=str(exc))
        if robots is not None and not await robots.can_fetch(normalized):
            return PageCapture(url=normalized, error="blocked by robots.txt")

        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            try:
                current = normalized
                visited = {current}
                for hop in range(MAX_REDIRECTS + 1):
                    response = await page.goto(
                        current, wait_until="domcontentloaded", timeout=self.settings.navigation_timeout_ms
                    )
                    location = getattr(response, "headers", {}).get(ROUTED_REDIRECT_HEADER)
                    if not location:
                        break
                    current = _redirect_target(current, location, root_domain)
                    if hop == MAX_REDIRECTS or current in visited:
                        raise UnsafeUrlError("redirect limit exceeded or redirect loop detected")
                    if robots is not None and not await robots.can_fetch(current):
                        raise UnsafeUrlError("redirect blocked by robots.txt")
                    visited.add(current)
                status = getattr(response, "status", None)
                if callable(status):
                    status = status()
                if status is None:
                    return PageCapture(normalized, error="browser navigation returned no HTTP response")
                final_url = normalize_url(page.url)
                if final_url != current:
                    raise UnsafeUrlError("unexpected browser navigation")
                status_error = _status_error(status)
                if status_error:
                    if _is_retryable_status(status) and attempt + 1 < attempts:
                        await asyncio.sleep(0.2 * (2**attempt))
                        continue
                    return PageCapture(normalized, int(status), error=status_error, final_url=final_url)
                try:
                    await page.wait_for_function(
                        "() => document.body && document.body.innerText && document.body.innerText.trim().length > 40",
                        timeout=self.settings.page_timeout_ms,
                    )
                except Exception as exc:
                    log_event(
                        self.logger,
                        logging.DEBUG,
                        "Meaningful-content wait ended without a match",
                        url=normalized,
                        error=str(exc)[:160],
                    )
                html = (await page.content())[: self.settings.max_raw_html_chars]
                if normalize_url(page.url) != final_url:
                    raise UnsafeUrlError("unexpected browser navigation during capture")
                if not html.strip():
                    return PageCapture(
                        normalized,
                        int(status) if status is not None else None,
                        error="empty page content",
                        final_url=final_url,
                    )
                return PageCapture(
                    normalized,
                    int(status) if status is not None else None,
                    html=html,
                    final_url=final_url,
                )
            except UnsafeUrlError as exc:
                return PageCapture(normalized, error=str(exc))
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
                transient = _is_retryable_exception(exc)
                if attempt + 1 < attempts and transient:
                    await asyncio.sleep(0.2 * (2**attempt))
                    continue
                return PageCapture(normalized, error=last_error, transport_failure=transient and current == normalized)
        return PageCapture(normalized, error="navigation failed")

    def _extract_capture(self, capture: PageCapture) -> PageCapture:
        if capture.error is not None:
            return capture
        try:
            extracted = extract_content(
                capture.html,
                capture.final_url or capture.url,
                max_chars=self.settings.max_content_chars_per_page,
            )
        except Exception as exc:
            capture.error = f"Content extraction failed: {type(exc).__name__}"
            return capture
        if not extracted.text.strip():
            capture.error = "empty extracted content"
        else:
            capture.extracted = extracted
        return capture

    async def _fetch_in_new_page(self, context: Any, url: str, domain: str, robots: RobotsPolicy) -> PageCapture:
        """Isolate navigations so an error or late redirect cannot interrupt the next URL."""

        page = await context.new_page()
        try:
            return await self.fetch_page(page, url, domain, robots)
        finally:
            if not page.is_closed():
                try:
                    await page.close()
                except PlaywrightError as exc:
                    log_event(self.logger, logging.DEBUG, "Browser page close failed", error=type(exc).__name__)

    async def _crawl_discovered(
        self, result: CrawlResult, homepage: PageCapture, fetch: Callable[[str], Awaitable[PageCapture]]
    ) -> None:
        """Use a bounded two-hop frontier and avoid filling the budget with one page type."""

        limit = max(self.settings.max_pages_per_domain * 3, 12)
        frontier: dict[str, tuple[LinkCandidate, int]] = {}
        seen = {homepage.url, homepage.final_url or homepage.url}
        discovered = {homepage.final_url or homepage.url}
        topics: Counter[str] = Counter()
        prefer_unlocalized = unlocalized_equivalent(homepage.final_url or homepage.url) is None

        def enqueue(page: PageCapture, depth: int) -> None:
            links = discover_internal_links(page.html, page.final_url or page.url, result.domain, limit=limit)
            known = seen | set(frontier) | {link.url for link in links}
            for link in links:
                if link.url in seen:
                    continue
                discovered.add(link.url)
                if prefer_unlocalized and unlocalized_equivalent(link.url) in known:
                    continue
                if link.url not in frontier or frontier[link.url][0].score < link.score:
                    frontier[link.url] = (link, depth)
            if prefer_unlocalized:
                for url in tuple(frontier):
                    if unlocalized_equivalent(url) in known:
                        frontier.pop(url)

        enqueue(homepage, 1)
        while frontier and len(result.pages) < self.settings.max_pages_per_domain:
            link, depth = max(
                frontier.values(), key=lambda item: (item[0].score - 48 * topics[page_topic(item[0].url)], -item[1])
            )
            frontier.pop(link.url)
            seen.add(link.url)
            capture = self._extract_capture(await fetch(link.url))
            result.pages.append(capture)
            if capture.error:
                result.errors.append(f"{capture.url}: {capture.error}")
                continue
            final_url = capture.final_url or capture.url
            seen.add(final_url)
            frontier.pop(final_url, None)
            topic = page_topic(final_url)
            topics[topic] += 1
            if depth == 1 and topic in {"company", "leadership", "product", "audience"}:
                enqueue(capture, 2)
        result.pages_discovered = len(discovered)

    async def _crawl_browser(self, domain: str, robots: RobotsPolicy) -> CrawlResult:
        if async_playwright is None:
            raise RuntimeError("Playwright is not installed")
        started = time.perf_counter()
        result = CrawlResult(
            domain=domain,
            homepage_url=f"https://{domain}/",
            pages_discovered=1,
            browser_used=True,
        )
        manager = await async_playwright().start()
        browser = None
        context = None
        closing = False
        try:
            browser = await manager.chromium.launch(headless=True)
            context = await browser.new_context(user_agent=self.settings.user_agent, service_workers="block")
            context.set_default_timeout(self.settings.page_timeout_ms)
            context.set_default_navigation_timeout(self.settings.navigation_timeout_ms)

            async def guard(route: Any) -> None:
                try:
                    await self._route_guard_for_domain(route, domain, robots)
                except PlaywrightError:
                    if not closing:
                        raise

            async def close_socket(socket_route: Any) -> None:
                await socket_route.close()

            await context.route("**/*", guard)
            await context.route_web_socket("**/*", close_socket)
            homepage = await self._fetch_in_new_page(context, result.homepage_url, domain, robots)
            if homepage.transport_failure:
                # HTTPS is always attempted first; HTTP is only a bounded fallback
                # for transport/TLS errors, not for an ordinary 404 response.
                http_homepage = await self._fetch_in_new_page(context, f"http://{domain}/", domain, robots)
                if http_homepage.error is None:
                    homepage = http_homepage
            homepage = self._extract_capture(homepage)
            result.homepage_url = homepage.final_url or homepage.url
            result.pages.append(homepage)
            if not homepage.succeeded:
                result.errors.append(f"Homepage failed: {homepage.error or 'unknown error'}")
                result.duration_seconds = round(time.perf_counter() - started, 3)
                return result

            await self._crawl_discovered(
                result, homepage, lambda url: self._fetch_in_new_page(context, url, domain, robots)
            )
            result.duration_seconds = round(time.perf_counter() - started, 3)
            return result
        finally:
            closing = True
            for resource in (context, browser):
                if resource is not None:
                    try:
                        await resource.close()
                    except Exception as exc:
                        log_event(
                            self.logger,
                            logging.DEBUG,
                            "Browser resource close failed",
                            resource=type(resource).__name__,
                            error=str(exc)[:160],
                        )
            try:
                await manager.stop()
            except Exception as exc:
                log_event(
                    self.logger,
                    logging.DEBUG,
                    "Playwright manager stop failed",
                    error=str(exc)[:160],
                )

    async def _fetch_http_page(
        self,
        client: httpx.AsyncClient,
        url: str,
        root_domain: str,
        robots: RobotsPolicy,
    ) -> PageCapture:
        try:
            normalized = normalize_url(url)
        except ValueError as exc:
            return PageCapture(url=url, error=str(exc))
        current = normalized
        visited = {current}
        for hop in range(MAX_REDIRECTS + 1):
            for attempt in range(self.settings.max_retries + 1):
                try:
                    await _check_destination(current, root_domain, robots)
                    async with client.stream("GET", current, follow_redirects=False) as response:
                        status = response.status_code
                        location = response.headers.get("location")
                        if status in REDIRECT_STATUSES and location:
                            destination = _redirect_target(current, location, root_domain)
                            if hop == MAX_REDIRECTS or destination in visited:
                                raise UnsafeUrlError("redirect limit exceeded or redirect loop detected")
                            current = destination
                            visited.add(current)
                            break
                        if not _is_retryable_status(status) or attempt == self.settings.max_retries:
                            return await self._capture_http_response(normalized, current, response)
                except httpx.TransportError as exc:
                    if attempt == self.settings.max_retries:
                        can_fallback = (
                            hop == 0
                            and isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
                            and "certificate" not in str(exc).casefold()
                        )
                        return PageCapture(
                            normalized,
                            error=f"{type(exc).__name__}: {str(exc)[:240]}",
                            final_url=current,
                            transport_failure=can_fallback,
                        )
                except httpx.HTTPError as exc:
                    return PageCapture(
                        normalized, error=f"{type(exc).__name__}: HTTP response failed", final_url=current
                    )
                except ValueError as exc:
                    return PageCapture(normalized, error=str(exc), final_url=current)
                await asyncio.sleep(0.2 * (2**attempt))
        return PageCapture(normalized, error="redirect limit exceeded", final_url=current)

    async def _capture_http_response(self, url: str, current: str, response: httpx.Response) -> PageCapture:
        status = response.status_code
        capture = PageCapture(url, status, error=_status_error(status), final_url=current)
        if capture.error:
            return capture
        content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        if content_type and content_type not in {"text/html", "application/xhtml+xml"}:
            capture.error = f"unsupported content type: {content_type}"
        else:
            capture.html = await _read_text(response, self.settings.max_raw_html_chars)
        return capture

    async def _crawl_http(self, domain: str, robots: RobotsPolicy, reason: str) -> CrawlResult:
        started = time.perf_counter()
        result = CrawlResult(
            domain=domain,
            homepage_url=f"https://{domain}/",
            pages_discovered=1,
            browser_used=False,
        )
        result.errors.append(reason)
        timeout = httpx.Timeout(self.settings.page_timeout_ms / 1000)
        async with httpx.AsyncClient(
            headers={"User-Agent": self.settings.user_agent}, timeout=timeout, trust_env=False
        ) as client:
            homepage = await self._fetch_http_page(client, result.homepage_url, domain, robots)
            if homepage.transport_failure:
                alternate = await self._fetch_http_page(client, f"http://{domain}/", domain, robots)
                if alternate.error is None:
                    homepage = alternate
            homepage = self._extract_capture(homepage)
            result.homepage_url = homepage.final_url or homepage.url
            result.pages.append(homepage)
            if not homepage.succeeded:
                result.errors.append(f"Homepage failed: {homepage.error or 'unknown error'}")
                result.duration_seconds = round(time.perf_counter() - started, 3)
                return result
            await self._crawl_discovered(
                result, homepage, lambda url: self._fetch_http_page(client, url, domain, robots)
            )
        result.duration_seconds = round(time.perf_counter() - started, 3)
        return result

    async def _crawl_valid_domain(self, domain: str, started: float) -> CrawlResult:
        """Run the network portion after syntax and DNS validation."""

        if not await asyncio.to_thread(resolves_to_public_host, domain):
            result = CrawlResult(
                domain=domain,
                homepage_url=f"https://{domain}/",
                errors=["DNS resolution failed or destination is not public"],
            )
            result.duration_seconds = round(time.perf_counter() - started, 3)
            return result
        robots = await RobotsPolicy.load(domain, self.settings, self.logger)
        try:
            return await self._crawl_browser(domain, robots)
        except Exception as exc:
            reason = f"Playwright crawl unavailable: {type(exc).__name__}: {str(exc)[:240]}"
            log_event(self.logger, logging.WARNING, "Falling back to HTTP crawl", domain=domain, error=reason)
            try:
                return await self._crawl_http(domain, robots, reason)
            except Exception as fallback_exc:
                result = CrawlResult(
                    domain=domain,
                    homepage_url=f"https://{domain}/",
                    errors=[reason, f"HTTP fallback failed: {type(fallback_exc).__name__}: {str(fallback_exc)[:240]}"],
                )
                result.duration_seconds = round(time.perf_counter() - started, 3)
                return result

    async def crawl(self, domain_value: str) -> CrawlResult:
        """Crawl one domain and isolate all failures inside its result."""

        started = time.perf_counter()
        try:
            domain = normalize_domain(domain_value)
        except InvalidDomainError as exc:
            result = CrawlResult(domain=str(domain_value), homepage_url="", errors=[f"Invalid domain: {exc}"])
            result.duration_seconds = round(time.perf_counter() - started, 3)
            return result
        try:
            return await asyncio.wait_for(
                self._crawl_valid_domain(domain, started),
                timeout=self.settings.domain_timeout_seconds,
            )
        except TimeoutError:
            result = CrawlResult(
                domain=domain,
                homepage_url=f"https://{domain}/",
                errors=[f"Domain crawl exceeded {self.settings.domain_timeout_seconds:.1f}s timeout"],
            )
            result.duration_seconds = round(time.perf_counter() - started, 3)
            return result
