"""Bounded, relevance-ranked internal link discovery."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from .utils import is_same_domain_or_subdomain, normalize_url

IMPORTANT_PATHS = {
    "about": 42,
    "about-us": 46,
    "company": 40,
    "contact": 38,
    "customers": 33,
    "leadership": 58,
    "pricing": 34,
    "product": 36,
    "products": 38,
    "platform": 42,
    "solutions": 30,
    "team": 44,
}

TOPIC_PRIORITY = {"home": 0, "leadership": 1, "company": 2, "audience": 3, "product": 4, "contact": 5}

BLOCKED_PATH_PARTS = {
    "account",
    "admin",
    "author",
    "blog",
    "calendar",
    "careers",
    "cart",
    "checkout",
    "comment",
    "comments",
    "community",
    "events",
    "feed",
    "jobs",
    "login",
    "logout",
    "press",
    "privacy",
    "register",
    "search",
    "signin",
    "signup",
    "tag",
    "terms",
    "webinar",
}

BLOCKED_EXTENSIONS = {
    ".7z",
    ".avi",
    ".css",
    ".csv",
    ".doc",
    ".docx",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".mp3",
    ".mp4",
    ".pdf",
    ".png",
    ".ppt",
    ".pptx",
    ".svg",
    ".webm",
    ".webp",
    ".xls",
    ".xlsx",
    ".xml",
    ".zip",
}


@dataclass(frozen=True, slots=True)
class LinkCandidate:
    """An internal URL with enough ranking context for a bounded crawl."""

    url: str
    anchor_text: str
    score: int
    reason: str


def _path_tokens(url: str) -> list[str]:
    path = urlsplit(url).path.lower().strip("/")
    return [token for token in re.split(r"[-_/]+", path) if token]


def page_topic(url: str) -> str:
    """Classify page intent by path, keeping audience and staff pages distinct."""

    parts = urlsplit(url).path.lower().strip("/").split("/")
    if not parts[0]:
        return "home"
    tokens = set(_path_tokens(url))
    if tokens & {"blog", "news"}:
        return "other"
    if "community" not in tokens and tokens & {"leadership", "executives", "founders", "team", "press", "media"}:
        return "leadership"
    if tokens & {"about", "company"} and not tokens & {"contact", "sales", "pricing"}:
        return "company"
    if "customers" in tokens:
        return "customer"
    if "use-cases" in parts or tokens & {
        "solutions",
        "industries",
        "enterprise",
        "developers",
        "startups",
    }:
        return "audience"
    if tokens & {"contact", "support", "sales"}:
        return "contact"
    if tokens & {"product", "products", "platform", "features", "pricing"}:
        return "product"
    return "other"


def unlocalized_equivalent(url: str) -> str | None:
    """Find a possible duplicate without assuming a language-only path is dispensable."""

    parsed = urlsplit(url)
    path, count = re.subn(r"^/[a-z]{2}(?:[-_][a-z]{2})?(?=/)", "", parsed.path, count=1, flags=re.IGNORECASE)
    return parsed._replace(path=path).geturl() if count else None


def _is_blocked(url: str) -> bool:
    parsed = urlsplit(url)
    path = parsed.path.lower()
    if any(path.endswith(extension) for extension in BLOCKED_EXTENSIONS):
        return True
    tokens = set(_path_tokens(url))
    # Company press kits often contain dated executive bios. Keep the hub, not press archives or releases.
    if parsed.path.lower().strip("/").split("/")[-1] in {"press", "press-media", "media-kit", "press-kit"}:
        tokens.discard("press")
    return bool(tokens & BLOCKED_PATH_PARTS)


def _score_url(url: str, anchor_text: str) -> tuple[int, str]:
    tokens = _path_tokens(url)
    text_tokens = set(re.split(r"[^a-z0-9]+", anchor_text.lower()))
    score = 5
    reasons: list[str] = []
    for token, points in IMPORTANT_PATHS.items():
        if token in tokens:
            score += points
            reasons.append(f"path:{token}")
        if token in text_tokens:
            score += max(4, points // 4)
            reasons.append(f"anchor:{token}")
    if len(tokens) == 1 and tokens:
        score += 4
    topic = page_topic(url)
    score += {"leadership": 85, "company": 25, "audience": 26, "contact": 15, "product": 12}.get(topic, 0)
    path = urlsplit(url).path.strip("/").lower()
    if path.startswith("customers/"):
        score -= 45
    if topic == "product" and "pricing" in tokens:
        score -= 25
    return score, ",".join(reasons) or "internal-link"


def discover_internal_links(
    html: str,
    base_url: str,
    root_domain: str,
    *,
    limit: int = 24,
) -> list[LinkCandidate]:
    """Extract and rank useful internal links without crawling the whole site."""

    soup = BeautifulSoup(html, "html.parser")
    by_url: dict[str, LinkCandidate] = {}
    for anchor in soup.select("a[href]"):
        href = anchor.get("href")
        if not isinstance(href, str) or not href.strip():
            continue
        try:
            candidate_url = normalize_url(href.strip(), base_url=base_url)
        except ValueError:
            continue
        parsed = urlsplit(candidate_url)
        if not is_same_domain_or_subdomain(parsed.hostname or "", root_domain):
            continue
        if _is_blocked(candidate_url):
            continue
        if normalize_url(base_url) == candidate_url:
            continue
        anchor_text = " ".join(anchor.stripped_strings)
        score, reason = _score_url(candidate_url, anchor_text)
        candidate = LinkCandidate(candidate_url, anchor_text[:200], score, reason)
        previous = by_url.get(candidate_url)
        if previous is None or candidate.score > previous.score:
            by_url[candidate_url] = candidate
    return sorted(by_url.values(), key=lambda item: (-item.score, item.url))[: max(0, limit)]
