"""Deterministic public email extraction with source attribution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

from .utils import is_same_domain_or_subdomain, normalize_whitespace

EMAIL_PATTERN = re.compile(
    r"(?<![\w.@+-])([A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+)(?![\w@-]|\.[\w.-])",
    re.IGNORECASE | re.ASCII,
)
EXCLUDED_DOMAINS = {"example.com", "example.org", "example.net", "domain.com", "email.com", "test.com"}
EXCLUDED_LOCAL_PARTS = {"test", "example", "sample", "foo", "bar", "root", "user", "username", "yourname"}


@dataclass(frozen=True, slots=True)
class EmailEvidence:
    """An email address and the page where it was publicly observed."""

    address: str
    source_url: str
    supporting_quote: str


def _is_plausible(address: str, source_host: str) -> bool:
    local, _, domain = address.lower().partition("@")
    return (
        bool(local)
        and bool(domain)
        and (domain not in EXCLUDED_DOMAINS or is_same_domain_or_subdomain(source_host, domain))
        and len(local) <= 64
        and not local.startswith(".")
        and not local.endswith(".")
        and ".." not in local
        and domain.rsplit(".", 1)[-1][0].isalpha()
        and local not in EXCLUDED_LOCAL_PARTS
        and not local.startswith(("noreply", "no-reply", "donotreply", "do-not-reply"))
        and len(address) <= 254
    )


def extract_email_evidence(html: str, source_url: str) -> list[EmailEvidence]:
    """Extract addresses from mailto links and visible text; never synthesize them."""

    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select("head, script, style, template, noscript, [hidden]"):
        node.decompose()
    source_host = urlsplit(source_url).hostname or ""
    candidates: list[tuple[str, str]] = []
    for anchor in soup.select("a[href^='mailto:' i]"):
        href = unquote(anchor["href"][7:].split("?", 1)[0].split("#", 1)[0])
        for match in EMAIL_PATTERN.findall(href):
            candidates.append((match, match))
    visible_text = normalize_whitespace(soup.get_text(" ", strip=True))
    for match in EMAIL_PATTERN.findall(visible_text):
        candidates.append((match, match))

    by_address: dict[str, EmailEvidence] = {}
    for raw, quote in candidates:
        address = raw.lower()
        if not _is_plausible(address, source_host):
            continue
        by_address.setdefault(address, EmailEvidence(address, source_url, quote[:240] or address))
    return [by_address[address] for address in sorted(by_address)]


def merge_email_evidence(items: list[EmailEvidence]) -> list[EmailEvidence]:
    """Deduplicate email evidence across pages while retaining first source."""

    result: list[EmailEvidence] = []
    seen: set[str] = set()
    for item in items:
        key = item.address.casefold()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result
