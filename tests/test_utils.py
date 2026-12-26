import socket

import pytest
from app.utils import InvalidDomainError, UnsafeUrlError, normalize_domain, normalize_url, resolves_to_public_host


def test_domain_normalization() -> None:
    assert normalize_domain(" HTTPS://WWW.Example.com/some/path?utm_source=x ") == "example.com"
    assert normalize_domain("example.com") == "example.com"


@pytest.mark.parametrize("value", ["localhost", "127.0.0.1", "http://192.168.1.4", "ftp://example.com"])
def test_unsafe_or_invalid_domains_are_rejected(value: str) -> None:
    with pytest.raises(InvalidDomainError):
        normalize_domain(value)


def test_url_validation_and_tracking_deduplication() -> None:
    assert normalize_url("https://Example.com/about/?utm_source=x&lang=en#team") == "https://example.com/about/?lang=en"
    with pytest.raises(UnsafeUrlError):
        normalize_url("javascript:alert(1)")


@pytest.mark.parametrize(
    ("translated", "allowed"),
    [
        ("64:ff9b::808:808", True),
        ("64:ff9b::a00:1", False),
        ("64:ff9b::7f00:1", False),
        ("64:ff9b::a9fe:1", False),
        ("64:ff9b::6440:1", False),
        ("64:ff9b::e000:1", False),
    ],
)
def test_dns_checks_embedded_ipv4_in_nat64_records(monkeypatch, translated: str, allowed: bool) -> None:
    def getaddrinfo(*args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("8.8.8.8", 0)),
            (socket.AF_INET6, socket.SOCK_STREAM, 0, "", (translated, 0, 0, 0)),
        ]

    monkeypatch.setattr("app.utils.socket.getaddrinfo", getaddrinfo)
    assert resolves_to_public_host("example.com") is allowed
