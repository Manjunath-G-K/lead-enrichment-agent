"""HTML cleaning and token-budgeted page content extraction."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

from bs4 import BeautifulSoup

from .utils import dedupe_strings, normalize_whitespace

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
    headings = dedupe_strings(node.get_text(" ", strip=True) for node in root.select("h1, h2, h3"))
    blocks: list[str] = []
    for node in root.select("h1, h2, h3, p, li, blockquote, td"):
        value = normalize_whitespace(node.get_text(" ", strip=True))
        if value and len(value) >= 2:
            blocks.append(value)
    if not blocks:
        blocks = [normalize_whitespace(root.get_text(" ", strip=True))]
    return "\n".join(dedupe_strings(blocks)), headings


def _truncate_by_blocks(blocks: Iterable[str], max_chars: int) -> str:
    """Keep whole blocks within the budget, preferring informative blocks."""

    unique = dedupe_strings(blocks)
    if not unique:
        return ""
    keywords = re.compile(
        r"\b(about|customer|client|developer|enterprise|platform|product|service|team|leader|"
        r"pricing|contact|integrat|workflow|business)\b",
        re.IGNORECASE,
    )
    ranked = sorted(enumerate(unique), key=lambda pair: (-len(keywords.findall(pair[1])), pair[0]))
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
    trafilatura_text = _trafilatura_text(str(soup))
    if len(trafilatura_text) >= 120 and len(trafilatura_text) >= len(soup_text) * 0.35:
        raw_blocks = [title, *headings, *trafilatura_text.splitlines()]
        method = "trafilatura"
    else:
        raw_blocks = [title, *headings, *soup_text.splitlines()]
        method = "beautifulsoup-fallback"
    text = _truncate_by_blocks(raw_blocks, max_chars)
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
    )


def deduplicate_pages(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    """Mark exact-content duplicates while retaining their source URLs."""

    seen: set[str] = set()
    for page in pages:
        if page.content_hash in seen:
            page.duplicate = True
        else:
            seen.add(page.content_hash)
    return pages


def build_llm_context(pages: list[ExtractedPage], *, max_chars: int = 45_000) -> str:
    """Build a source-labelled context while dropping duplicate page content."""

    deduplicate_pages(pages)
    usable = [page for page in pages if page.text and not page.duplicate]
    usable.sort(key=lambda page: (0 if page.url.rstrip("/").count("/") <= 2 else 1, page.url))
    chunks: list[str] = []
    used = 0
    for page in usable:
        prefix = f"[PAGE URL: {page.url}]\n"
        suffix = "\n[/PAGE]"
        available = max_chars - used - len(prefix) - len(suffix)
        if available < 250:
            break
        body = _truncate_by_blocks(page.text.splitlines(), available)
        if not body:
            continue
        chunk = f"{prefix}{body}{suffix}"
        chunks.append(chunk)
        used += len(chunk)
        if used >= max_chars:
            break
    return "\n\n".join(chunks)
