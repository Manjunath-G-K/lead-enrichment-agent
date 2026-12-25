from app.content_extractor import build_llm_context, deduplicate_pages, extract_content


def test_content_cleaning_removes_boilerplate_and_preserves_headings() -> None:
    html = """
    <html><head><title>Signal Example</title><script>alert('ignore')</script></head>
    <body><nav>Navigation noise</nav><main><h1>About Signal Example</h1>
    <p>Signal Example helps operations teams automate research workflows.</p>
    <p>Customers use the platform to enrich account data.</p></main><footer>Footer noise</footer></body></html>
    """
    page = extract_content(html, "https://example.com/about", max_chars=500)
    assert "Navigation noise" not in page.text
    assert "Footer noise" not in page.text
    assert "operations teams" in page.text
    assert "About Signal Example" in page.headings
    assert page.characters <= 500


def test_content_deduplication_avoids_duplicate_llm_context() -> None:
    html = "<main><h1>Example</h1><p>Useful company information for developers.</p></main>"
    first = extract_content(html, "https://example.com/", max_chars=500)
    second = extract_content(html, "https://example.com/about", max_chars=500)
    pages = deduplicate_pages([first, second])
    assert pages[1].duplicate is True
    context = build_llm_context(pages, max_chars=2_000)
    assert context.count("Useful company information") == 1
