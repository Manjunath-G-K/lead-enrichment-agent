"""Optional Tavily search adapter for externally discovered LinkedIn hints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from .utils import normalize_url


class SearchError(RuntimeError):
    """Raised when an optional search request cannot be used safely."""


@dataclass(frozen=True, slots=True)
class SearchHint:
    """A search result used only as an external discovery hint."""

    title: str
    url: str
    snippet: str


def _company_tokens(company_name: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", company_name.casefold()) if len(token) > 2]


class TavilySearchClient:
    """Minimal async Tavily client; it never scrapes search-result HTML."""

    endpoint = "https://api.tavily.com/search"

    def __init__(self, api_key: str, *, timeout_seconds: float = 12.0) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API key must not be empty")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def search_leadership(self, company_name: str, domain: str) -> list[SearchHint]:
        """Return validated LinkedIn `/in/` results matching the company name."""

        query = f'"{company_name}" leadership site:linkedin.com/in {domain}'
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    self.endpoint,
                    json={
                        "api_key": self.api_key,
                        "query": query,
                        "search_depth": "basic",
                        "max_results": 5,
                        "include_answer": False,
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchError(f"Tavily request failed: {type(exc).__name__}: {str(exc)[:240]}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise SearchError("Tavily response did not contain a results list")
        tokens = _company_tokens(company_name)
        hints: list[SearchHint] = []
        for result in payload["results"]:
            if not isinstance(result, dict):
                continue
            raw_url = result.get("url")
            title = str(result.get("title") or "").strip()
            snippet = str(result.get("content") or result.get("snippet") or "").strip()
            if not isinstance(raw_url, str) or not raw_url:
                continue
            try:
                url = normalize_url(raw_url)
            except ValueError:
                continue
            parsed = urlsplit(url)
            searchable = f"{title} {snippet}".casefold()
            if (
                parsed.hostname not in {"linkedin.com", "www.linkedin.com"}
                or not parsed.path.lower().startswith("/in/")
                or not tokens
                or not any(token in searchable for token in tokens)
            ):
                continue
            hints.append(SearchHint(title=title[:240], url=url, snippet=snippet[:600]))
        return hints
