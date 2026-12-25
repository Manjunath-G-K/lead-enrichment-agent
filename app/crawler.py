"""Bounded Playwright crawler with safe navigation and HTTP fallback."""

from __future__ import annotations

import asyncio
import logging
import time
import urllib.robotparser
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from .config import Settings
from .content_extractor import ExtractedPage, extract_content
from .discovery import discover_internal_links
from .logger import log_event
from .utils import (
    InvalidDomainError,
    UnsafeUrlError,
    is_safe_hostname,
    is_same_domain_or_subdomain,
    normalize_domain,
    normalize_url,
    resolves_to_public_host,
)

try:  # Playwright is a declared dependency but import lazily for crawl-only tests.
    from playwright.async_api import async_playwright
except ImportError:  # pragma: no cover - exercised in environments without dependencies
    async_playwright = None  # type: ignore[assignment]


@dataclass(slots=True)
class PageCapture:
    """The raw and extracted outcome for one attempted URL."""

    url: str
    status_code: int | None = None
    html: str = ""
    extracted: ExtractedPage | None = None
    error: str | None = None
    final_url: str | None = None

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
    async def load(cls, domain: str, settings: Settings, logger: logging.Logger) -> "RobotsPolicy":
        robots_url = f"https://{domain}/robots.txt"
        parser = urllib.robotparser.RobotFileParser(robots_url)
        try:
            async with httpx.AsyncClient(
                headers={"User-Agent": settings.user_agent},
                timeout=settings.robots_timeout_seconds,
                follow_redirects=False,
            ) as client:
                response = await client.get(robots_url)
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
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
        for marker in ("timeout", "timedout", "connection", "net::err", "target closed", "browser has been closed")
    )


def _status_error(status_code: int | None) -> str | None:
    if status_code is None or status_code < 400:
        return None
    return f"HTTP {status_code}"


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code in {408, 425, 429} or (status_code is not None and status_code >= 500)


class Crawler:
    """Sequential per-domain crawler with bounded page count and retries."""

    def __init__(self, settings: Settings, *, logger: logging.Logger | None = None) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger(__name__)
        self._public_host_cache: dict[str, bool] = {}

    async def _route_guard(self, route: Any) -> None:
        """Block unsafe browser resources without blocking public CDNs."""

        request_url = route.request.url
        if request_url.startswith(("data:", "blob:", "about:")):
            await route.continue_()
            return
        try:
            parsed = urlsplit(request_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or not is_safe_hostname(parsed.hostname):
                await route.abort("blockedbyclient")
                return
            host = parsed.hostname.lower().rstrip(".")
            if host not in self._public_host_cache:
                self._public_host_cache[host] = await asyncio.to_thread(resolves_to_public_host, host)
            if not self._public_host_cache[host]:
                await route.abort("blockedbyclient")
                return
        except (ValueError, UnsafeUrlError):
            await route.abort("blockedbyclient")
            return
        await route.continue_()

    async def _route_guard_for_domain(self, route: Any, root_domain: str) -> None:
        """Apply resource safety and reject cross-domain main-frame redirects."""

        request = route.request
        if request.url.startswith(("about:", "data:", "blob:")):
            await self._route_guard(route)
            return
        is_navigation = request.is_navigation_request() if hasattr(request, "is_navigation_request") else False
        if is_navigation:
            try:
                parsed = urlsplit(request.url)
                if not parsed.hostname or not is_same_domain_or_subdomain(parsed.hostname, root_domain):
                    await route.abort("blockedbyclient")
                    return
            except ValueError:
                await route.abort("blockedbyclient")
                return
        await self._route_guard(route)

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
        last_error = "navigation failed"
        for attempt in range(attempts):
            try:
                response = await page.goto(
                    normalized,
                    wait_until="domcontentloaded",
                    timeout=self.settings.navigation_timeout_ms,
                )
                status = getattr(response, "status", None)
                if callable(status):
                    status = status()
                final_url = getattr(page, "url", normalized) or normalized
                final_url = normalize_url(final_url)
                if not is_same_domain_or_subdomain(urlsplit(final_url).hostname or "", root_domain):
                    return PageCapture(
                        normalized,
                        status,
                        error="unsafe redirect outside company domain",
                        final_url=final_url,
                    )
                status_error = _status_error(status)
                if status_error:
                    if _is_retryable_status(status) and attempt + 1 < attempts:
                        await asyncio.sleep(0.2 * (2**attempt))
                        continue
                    return PageCapture(normalized, int(status), error=status_error, final_url=final_url)
                try:
                    await page.wait_for_load_state("networkidle", timeout=min(self.settings.page_timeout_ms, 5_000))
                except Exception as exc:
                    # Network idle is often impossible for analytics-heavy sites;
                    # the content-length check below is the meaningful wait.
                    log_event(
                        self.logger,
                        logging.DEBUG,
                        "Network-idle wait skipped",
                        url=normalized,
                        error=str(exc)[:160],
                    )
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
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
                if attempt + 1 < attempts and _is_retryable_exception(exc):
                    await asyncio.sleep(0.2 * (2**attempt))
                    continue
                return PageCapture(normalized, error=last_error)
        return PageCapture(normalized, error=last_error)

    def _extract_capture(self, capture: PageCapture) -> PageCapture:
        if capture.error is not None:
            return capture
        extracted = extract_content(
            capture.html,
            capture.final_url or capture.url,
            max_chars=self.settings.max_content_chars_per_page,
        )
        if not extracted.text.strip():
            capture.error = "empty extracted content"
        else:
            capture.extracted = extracted
        return capture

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
        try:
            browser = await manager.chromium.launch(headless=True)
            context = await browser.new_context(user_agent=self.settings.user_agent)
            context.set_default_timeout(self.settings.page_timeout_ms)
            context.set_default_navigation_timeout(self.settings.navigation_timeout_ms)
            await context.route("**/*", lambda route: self._route_guard_for_domain(route, domain))
            page = await context.new_page()
            homepage = await self.fetch_page(page, result.homepage_url, domain, robots)
            if homepage.error and homepage.status_code is None:
                # HTTPS is always attempted first; HTTP is only a bounded fallback
                # for transport/TLS errors, not for an ordinary 404 response.
                http_homepage = await self.fetch_page(page, f"http://{domain}/", domain, robots)
                if http_homepage.error is None:
                    result.homepage_url = http_homepage.final_url or http_homepage.url
                    homepage = http_homepage
            homepage = self._extract_capture(homepage)
            result.pages.append(homepage)
            if not homepage.succeeded:
                result.errors.append(f"Homepage failed: {homepage.error or 'unknown error'}")
                result.duration_seconds = round(time.perf_counter() - started, 3)
                return result

            links = discover_internal_links(
                homepage.html,
                homepage.final_url or homepage.url,
                domain,
                limit=max(self.settings.max_pages_per_domain * 3, 12),
            )
            result.pages_discovered = len(links) + 1
            for link in links[: max(0, self.settings.max_pages_per_domain - 1)]:
                capture = await self.fetch_page(page, link.url, domain, robots)
                capture = self._extract_capture(capture)
                result.pages.append(capture)
                if capture.error:
                    result.errors.append(f"{capture.url}: {capture.error}")
            result.duration_seconds = round(time.perf_counter() - started, 3)
            return result
        finally:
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
        if not is_same_domain_or_subdomain(urlsplit(normalized).hostname or "", root_domain):
            return PageCapture(normalized, error="navigation left the company domain")
        if not await robots.can_fetch(normalized):
            return PageCapture(normalized, error="blocked by robots.txt")
        current = normalized
        for _ in range(4):
            response = None
            last_exception: Exception | None = None
            for attempt in range(self.settings.max_retries + 1):
                try:
                    response = await client.get(current, follow_redirects=False)
                    if _is_retryable_status(response.status_code) and attempt < self.settings.max_retries:
                        await asyncio.sleep(0.2 * (2**attempt))
                        continue
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exception = exc
                    if attempt < self.settings.max_retries:
                        await asyncio.sleep(0.2 * (2**attempt))
                        continue
            if response is None:
                exc = last_exception or RuntimeError("HTTP request failed")
                return PageCapture(current, error=f"{type(exc).__name__}: {str(exc)[:240]}")
            status_error = _status_error(response.status_code)
            if 300 <= response.status_code < 400 and response.headers.get("location"):
                try:
                    destination = normalize_url(urljoin(current, response.headers["location"]))
                except ValueError as exc:
                    return PageCapture(current, response.status_code, error=f"unsafe redirect: {exc}")
                if not is_same_domain_or_subdomain(urlsplit(destination).hostname or "", root_domain):
                    return PageCapture(current, response.status_code, error="unsafe redirect outside company domain")
                current = destination
                continue
            if status_error:
                return PageCapture(current, response.status_code, error=status_error, final_url=current)
            content_type = response.headers.get("content-type", "").lower()
            if content_type and not any(kind in content_type for kind in ("text/html", "application/xhtml")):
                return PageCapture(current, response.status_code, error=f"unsupported content type: {content_type}")
            return PageCapture(
                current,
                response.status_code,
                html=response.text[: self.settings.max_raw_html_chars],
                final_url=current,
            )
        return PageCapture(current, error="too many redirects")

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
        async with httpx.AsyncClient(headers={"User-Agent": self.settings.user_agent}, timeout=timeout) as client:
            homepage = await self._fetch_http_page(client, result.homepage_url, domain, robots)
            if homepage.error and homepage.status_code is None:
                alternate = await self._fetch_http_page(client, f"http://{domain}/", domain, robots)
                if alternate.error is None:
                    result.homepage_url = alternate.final_url or alternate.url
                    homepage = alternate
            homepage = self._extract_capture(homepage)
            result.pages.append(homepage)
            if not homepage.succeeded:
                result.errors.append(f"Homepage failed: {homepage.error or 'unknown error'}")
                result.duration_seconds = round(time.perf_counter() - started, 3)
                return result
            links = discover_internal_links(
                homepage.html,
                homepage.final_url or homepage.url,
                domain,
                limit=max(self.settings.max_pages_per_domain * 3, 12),
            )
            result.pages_discovered = len(links) + 1
            for link in links[: max(0, self.settings.max_pages_per_domain - 1)]:
                capture = self._extract_capture(await self._fetch_http_page(client, link.url, domain, robots))
                result.pages.append(capture)
                if capture.error:
                    result.errors.append(f"{capture.url}: {capture.error}")
        result.duration_seconds = round(time.perf_counter() - started, 3)
        return result

    async def _crawl_valid_domain(self, domain: str, started: float) -> CrawlResult:
        """Run the network portion after syntax and DNS validation."""

        if domain not in self._public_host_cache:
            self._public_host_cache[domain] = await asyncio.to_thread(resolves_to_public_host, domain)
        if not self._public_host_cache[domain]:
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
        except asyncio.TimeoutError:
            result = CrawlResult(
                domain=domain,
                homepage_url=f"https://{domain}/",
                errors=[f"Domain crawl exceeded {self.settings.domain_timeout_seconds:.1f}s timeout"],
            )
            result.duration_seconds = round(time.perf_counter() - started, 3)
            return result
