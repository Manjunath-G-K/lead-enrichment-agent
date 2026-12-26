"""HTML cleaning and token-budgeted page content extraction."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

from .discovery import TOPIC_PRIORITY, page_topic
from .utils import contains_phrase, dedupe_strings, normalize_domain, normalize_linkedin_profile, normalize_whitespace

try:  # Trafilatura is an optional runtime fallback in constrained environments.
    import trafilatura
except ImportError:  # pragma: no cover - exercised only when dependency is absent
    trafilatura = None


@dataclass(slots=True)
class ExtractedPage:
    """Clean page text and measured extraction statistics."""

    url: str
    title: str
    text: str
    headings: list[str]
    characters: int
    words: int
    method: str
    content_hash: str
    duplicate: bool = False
    priority_blocks: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class OfficialBio:
    name: str
    role: str
    linkedin_url: str | None
    supporting_quote: str | None = None

    @property
    def quote(self) -> str:
        return self.supporting_quote or f"{self.name} {self.role}"


BIO_HEADINGS = ("h2", "h3", "h4", "h5", "h6")
LEADERSHIP_TITLE = re.compile(
    r"^(?:(?:co[- ]?)?founder|CEO|CTO|CFO|COO|CMO|chief\s+\w+|president|general counsel|"
    r"(?:senior\s+|executive\s+)?vice president|VP|managing director)\b",
    re.IGNORECASE,
)


def _bio_blocks(soup: BeautifulSoup, url: str) -> list[OfficialBio]:
    result: list[OfficialBio] = []
    root = soup.find("main") or soup.body or soup
    company = normalize_domain(url).split(".")[0]
    roster = any(
        re.fullmatch(
            r"(?:our\s+|meet (?:our|the)\s+)?(?:executive\s+|leadership\s+)?(?:team|leadership|executives)",
            heading.get_text(" ", strip=True),
            re.IGNORECASE,
        )
        for heading in root.find_all(["h1", "h2", "h3"])
    )
    for heading in root.find_all(BIO_HEADINGS):
        name = normalize_whitespace(heading.get_text(" ", strip=True))
        parts = name.split()
        if not (2 <= len(parts) <= 5 and parts[0].istitle() and parts[-1][0].isupper()):
            continue
        role = next(
            (
                str(node).strip()
                for node in heading.find_all_next(string=True, limit=12)
                if heading not in node.parents and str(node).strip()
            ),
            "",
        )
        if not (role and len(role) <= 95 and any(LEADERSHIP_TITLE.match(part.strip()) for part in role.split("/"))):
            continue
        if re.match(r"^(?:former|previous|retired)\b", role, re.IGNORECASE):
            continue
        if re.search(r"\b(?:of|at)\b", role, re.IGNORECASE) and not contains_phrase(role, company):
            if not re.match(r"^(?:VP|vice president|chief)\b", role, re.IGNORECASE):
                continue
        if heading.find_parent(["blockquote", "figure", "aside"]):
            continue
        profiles: set[str] = set()
        passages: list[str] = []
        for node in heading.find_all_next([*BIO_HEADINGS, "h1", "p", "a"], limit=24):
            if node.name in {*BIO_HEADINGS, "h1"} or all(parent is not root for parent in node.parents):
                break
            if node.name == "p":
                passages.append(node.get_text(" ", strip=True))
                continue
            url = normalize_linkedin_profile(node.get("href", ""))
            label = f"{node.get_text(' ', strip=True)} {node.get('aria-label', '')}"
            card = next(
                (
                    parent
                    for parent in heading.parents
                    if isinstance(parent, Tag) and any(parent is owner for owner in node.parents)
                ),
                None,
            )
            in_card = (
                card is not None and len(card.find_all(BIO_HEADINGS, limit=2)) == 1 and len(card.get_text()) <= 1800
            )
            if url and (
                contains_phrase(label, name) or (in_card and (contains_phrase(label, parts[0]) or not label.strip()))
            ):
                profiles.add(url)
        biography = " ".join(passages)
        if not roster and not any(
            contains_phrase(biography, f"{relation} {company}")
            for relation in (
                "founded",
                "co-founded",
                "help found",
                "helped found",
                "creating",
                "created",
                "started",
                "launched",
            )
        ):
            continue
        result.append(OfficialBio(name, role, next(iter(profiles)) if len(profiles) == 1 else None))
    return result


def extract_official_bios(html: str, url: str) -> list[OfficialBio]:
    """Read explicitly titled biographies on a first-party staff or press page."""

    return _bio_blocks(_clean_soup(html), url) if page_topic(url) == "leadership" else []


def extract_affiliated_bios(text: str, url: str, company: str) -> list[OfficialBio]:
    """Recover a named executive only from an explicit, local name/title/employer statement."""

    if page_topic(url) not in {"company", "contact", "leadership"} or not company:
        return []
    pattern = re.compile(
        r"(?<![\w'-])(?P<name>[A-Z][\w’'-]+(?: [A-Z][\w’'-]+){1,3}),\s*"
        r"(?P<role>[^.,;:\n]{2,80}?)\s+(?:of|at)\s+"
        rf"(?i:{re.escape(company)})(?=[,.;:]|\s+(?:serves|is|leads|oversees|has)\b|$)"
    )
    return [
        OfficialBio(match["name"], match["role"].strip(), None, match[0])
        for match in pattern.finditer(text)
        if LEADERSHIP_TITLE.match(match["role"].strip())
    ]


def _clean_soup(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "html.parser")
    for selector in (
        "script",
        "style",
        "svg",
        "iframe",
        "noscript",
        "template",
        "canvas",
        "nav",
        "footer",
        "aside",
        "form",
        "[aria-hidden='true']",
        ".cookie-banner",
        ".cookie-consent",
        ".modal",
        ".popup",
    ):
        for node in soup.select(selector):
            node.decompose()
    return soup


def _paragraphs_from_soup(soup: BeautifulSoup) -> tuple[str, list[str]]:
    root = soup.find("main") or soup.find("article") or soup.body or soup
    headings = dedupe_strings(node.get_text(" ", strip=True) for node in root.select("h1, h2, h3, h4, h5, h6"))
    blocks: list[str] = []
    for node in root.select("h1, h2, h3, h4, h5, h6, p, li, blockquote, td"):
        value = normalize_whitespace(node.get_text(" ", strip=True))
        if value and len(value) >= 2:
            blocks.append(value)
    if not blocks:
        blocks = [normalize_whitespace(root.get_text(" ", strip=True))]
    return "\n".join(dedupe_strings(blocks)), headings


def _truncate_by_blocks(blocks: Iterable[str], max_chars: int, *, priority: Iterable[str] = ()) -> str:
    """Keep whole blocks within the budget, preferring informative blocks."""

    unique = dedupe_strings(blocks)
    if not unique:
        return ""
    keywords = re.compile(
        r"\b(about|customer|client|developer|enterprise|platform|product|service|team|leader|"
        r"pricing|contact|integrat|workflow|business)\b",
        re.IGNORECASE,
    )
    preferred = set(priority)
    ranked = sorted(
        enumerate(unique), key=lambda pair: (pair[1] not in preferred, -len(keywords.findall(pair[1])), pair[0])
    )
    selected: list[tuple[int, str]] = []
    used = 0
    for index, block in ranked:
        extra = len(block) + (1 if selected else 0)
        if used + extra > max_chars:
            continue
        selected.append((index, block))
        used += extra
    if not selected:
        return unique[0][:max_chars].rstrip()
    selected.sort(key=lambda pair: pair[0])
    return "\n".join(block for _, block in selected)


def _trafilatura_text(html: str) -> str:
    if trafilatura is None:
        return ""
    try:
        result = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            include_links=False,
            favor_precision=True,
            output_format="txt",
        )
    except Exception as exc:
        logging.getLogger(__name__).debug("Trafilatura extraction failed: %s", str(exc)[:200])
        return ""
    return normalize_whitespace(result or "")


def extract_content(html: str, url: str, *, max_chars: int = 12_000) -> ExtractedPage:
    """Remove boilerplate and return clean, bounded content for one page."""

    soup = _clean_soup(html)
    title = normalize_whitespace(soup.title.get_text(" ", strip=True)) if soup.title else ""
    soup_text, headings = _paragraphs_from_soup(soup)
    leadership = page_topic(url) == "leadership"
    bios = _bio_blocks(soup, url) if leadership else []
    trafilatura_text = "" if leadership else _trafilatura_text(str(soup))
    if len(trafilatura_text) >= 120 and len(trafilatura_text) >= len(soup_text) * 0.35:
        raw_blocks = [title, *headings, *trafilatura_text.splitlines()]
        method = "trafilatura"
    else:
        raw_blocks = [title, *(bio.quote for bio in bios), *soup_text.splitlines()]
        method = "beautifulsoup-fallback"
    priority_blocks = [bio.quote for bio in bios]
    text = _truncate_by_blocks(raw_blocks, max_chars, priority=priority_blocks)
    digest = hashlib.sha256(re.sub(r"\s+", " ", text).casefold().encode("utf-8")).hexdigest()
    return ExtractedPage(
        url=url,
        title=title[:300],
        text=text,
        headings=headings[:30],
        characters=len(text),
        words=len(text.split()),
        method=method,
        content_hash=digest,
        priority_blocks=priority_blocks,
    )


def deduplicate_pages(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    """Mark exact-content duplicates while retaining their source URLs."""

    seen: set[str] = set()
    for page in pages:
        page.duplicate = page.content_hash in seen
        seen.add(page.content_hash)
    return pages


def build_llm_context(pages: list[ExtractedPage], *, max_chars: int = 45_000) -> str:
    """Build a source-labelled context while dropping duplicate page content."""

    deduplicate_pages(pages)
    usable = [page for page in pages if page.text and not page.duplicate]
    usable.sort(key=lambda page: TOPIC_PRIORITY.get(page_topic(page.url), 6))
    chunks: list[str] = []
    used = 0
    for index, page in enumerate(usable):
        prefix = f"[PAGE URL: {page.url}]\n"
        suffix = "\n[/PAGE]"
        separator_size = 2 if chunks else 0
        available = max_chars - used - len(prefix) - len(suffix) - separator_size
        if available <= 0:
            continue
        # Share the budget with later sources. Short pages leave unused space for the rest.
        share = (max_chars - used) // (len(usable) - index) - len(prefix) - len(suffix) - separator_size
        body = (
            _truncate_by_blocks(page.text.splitlines(), min(available, share), priority=page.priority_blocks)
            if share > 0
            else ""
        )
        if not body:
            continue
        chunk = f"{prefix}{body}{suffix}"
        chunks.append(chunk)
        used += len(chunk) + separator_size
        if used >= max_chars:
            break
    return "\n\n".join(chunks)
