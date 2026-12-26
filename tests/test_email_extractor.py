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


def test_email_extracts_punctuation_and_encoded_mailto_but_ignores_hidden_or_invalid_values() -> None:
    html = """
    <a href="MAILTO:Sales%2Bweb%40acme.dev,help%40acme.dev?bcc=private@acme.dev">Contact</a>
    <p>Write to press@acme.dev. Do not use a..b@acme.dev, .typo@acme.dev or sales@acme.123.</p>
    <p>Unrelated placeholder help@example.org.</p>
    <template><a href="mailto:hidden@acme.dev">Email</a></template>
    <p hidden>private@acme.dev</p>
    """
    items = extract_email_evidence(html, "https://acme.dev/contact")
    assert [item.address for item in items] == ["help@acme.dev", "press@acme.dev", "sales+web@acme.dev"]
    assert items[-1].supporting_quote == "Sales+web@acme.dev"
    assert all(item.source_url == "https://acme.dev/contact" for item in items)
