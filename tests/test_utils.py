import pytest

from app.utils import InvalidDomainError, UnsafeUrlError, normalize_domain, normalize_url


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
