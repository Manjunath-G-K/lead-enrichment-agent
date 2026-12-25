"""Shared URL, text and validation utilities."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit


TRACKING_QUERY_KEYS = {
    "_ga",
    "_gl",
    "campaign",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "referrer",
    "source",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
}


class InvalidDomainError(ValueError):
    """Raised when a user-supplied domain is invalid or unsafe."""


class UnsafeUrlError(ValueError):
    """Raised when a URL could access a local or otherwise unsafe destination."""


def is_safe_hostname(hostname: str) -> bool:
    """Reject loopback, private, link-local and local-only hostnames."""

    host = hostname.lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain", "broadcasthost"} or host.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return bool(re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", host)) and ".." not in host
    return not (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def resolves_to_public_host(hostname: str) -> bool:
    """Resolve a hostname and reject any private or local address it returns."""

    if not is_safe_hostname(hostname):
        return False
    try:
        addresses = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    resolved = {str(item[4][0]) for item in addresses if item[4]}
    return bool(resolved) and all(is_safe_hostname(address) for address in resolved)


def normalize_domain(value: str) -> str:
    """Normalize a domain or URL to a lowercase hostname.

    Schemes, a leading ``www.``, paths, fragments and query parameters are
    removed.  Credentials, non-HTTP schemes and local/private hosts are
    rejected before any network request is attempted.
    """

    raw = value.strip()
    if not raw:
        raise InvalidDomainError("domain must not be empty")
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise InvalidDomainError("domain is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
        raise InvalidDomainError("only public HTTP(S) domains without credentials are allowed")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise InvalidDomainError("domain port is invalid") from exc
    try:
        host = parsed.hostname
    except ValueError as exc:
        raise InvalidDomainError("domain hostname is invalid") from exc
    if not host:
        raise InvalidDomainError("domain must include a hostname")
    try:
        host = host.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError as exc:
        raise InvalidDomainError("domain contains an invalid hostname") from exc
    if host.startswith("www."):
        host = host[4:]
    if not is_safe_hostname(host) or "." not in host:
        raise InvalidDomainError("localhost, private IPs and single-label hosts are not allowed")
    return host


def strip_tracking_parameters(query: str) -> str:
    """Remove known tracking keys while retaining functional query parameters."""

    pairs = [
        (key, value)
        for key, value in parse_qsl(query, keep_blank_values=True)
        if key.lower() not in TRACKING_QUERY_KEYS
    ]
    return urlencode(pairs, doseq=True)


def normalize_url(url: str, *, base_url: str | None = None) -> str:
    """Normalize an HTTP(S) URL for deduplication and safe navigation."""

    candidate = urljoin(base_url, url) if base_url else url
    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise UnsafeUrlError("URL is malformed") from exc
    try:
        parsed_hostname = parsed.hostname
    except ValueError as exc:
        raise UnsafeUrlError("URL hostname is invalid") from exc
    if parsed.scheme not in {"http", "https"} or not parsed_hostname:
        raise UnsafeUrlError("only HTTP(S) URLs are supported")
    try:
        is_literal_ip = ipaddress.ip_address(parsed_hostname) is not None
    except ValueError:
        is_literal_ip = False
    if is_literal_ip and ":" in parsed_hostname:
        raise UnsafeUrlError("IPv6 URLs are not supported")
    if (
        parsed.username
        or parsed.password
        or not is_safe_hostname(parsed_hostname)
        or (not is_literal_ip and "." not in parsed_hostname)
    ):
        raise UnsafeUrlError("URL destination is not allowed")
    host = parsed_hostname.lower().rstrip(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise UnsafeUrlError("URL hostname is invalid") from exc
    try:
        port = parsed.port
    except ValueError as exc:
        raise UnsafeUrlError("URL port is invalid") from exc
    netloc = host
    if port and not ((parsed.scheme == "https" and port == 443) or (parsed.scheme == "http" and port == 80)):
        netloc = f"{host}:{port}"
    path = parsed.path or "/"
    query = strip_tracking_parameters(parsed.query)
    return urlunsplit((parsed.scheme, netloc, path, query, ""))


def is_same_domain_or_subdomain(hostname: str, root_domain: str) -> bool:
    """Return whether ``hostname`` is the root or a legitimate subdomain."""

    host = hostname.lower().rstrip(".")
    root = root_domain.lower().rstrip(".")
    return host == root or host.endswith(f".{root}")


def is_http_url(value: str) -> bool:
    """Return whether a string is a syntactically valid public HTTP(S) URL."""

    try:
        normalize_url(value)
    except (UnsafeUrlError, ValueError):
        return False
    return True


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace while preserving paragraph boundaries."""

    lines = [re.sub(r"\s+", " ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    compact: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank:
                compact.append("")
            previous_blank = True
        else:
            compact.append(line)
            previous_blank = False
    return "\n".join(compact).strip()


def dedupe_strings(values: Iterable[str]) -> list[str]:
    """Deduplicate strings case-insensitively while retaining first-seen order."""

    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = normalize_whitespace(value).strip(" -\t")
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def count_sentences(text: str) -> int:
    """Count ordinary prose sentences without treating decimal points as endings."""

    cleaned = re.sub(r"\b(?:e\.g|i\.e|etc|mr|mrs|dr|vs)\.", "", text, flags=re.IGNORECASE)
    return len(re.findall(r"[^.!?]*(?:[.!?](?=\s|$))", cleaned))


def sentence_count_is_two(text: str) -> bool:
    """Return whether text contains exactly two sentence endings."""

    return count_sentences(text) == 2
