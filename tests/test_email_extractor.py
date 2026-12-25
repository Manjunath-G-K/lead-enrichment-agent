from app.email_extractor import extract_email_evidence, merge_email_evidence


def test_email_extraction_is_deterministic_and_excludes_examples() -> None:
    html = """
    <main>
      <a href='mailto:Sales@Example.org?subject=hello'>Sales</a>
      <a href='mailto:noreply@example.org'>No reply</a>
      <p>sales@example.org and support@example.org</p>
      <p>fake@example.com test@test.com</p>
    </main>
    """
    items = extract_email_evidence(html, "https://example.org/contact")
    items = merge_email_evidence(items + items)
    assert [item.address for item in items] == ["sales@example.org", "support@example.org"]
    assert all(item.source_url == "https://example.org/contact" for item in items)
