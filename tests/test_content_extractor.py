from app.content_extractor import (
    build_llm_context,
    deduplicate_pages,
    extract_affiliated_bios,
    extract_content,
    extract_official_bios,
)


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


def test_context_reserves_space_for_audience_and_leadership_pages() -> None:
    product_html = "<main>" + "".join(f"<p>Product feature number {i} for teams and customers.</p>" for i in range(40))
    pages = [
        extract_content(product_html, "https://example.com/product"),
        extract_content("<main><p>Pricing and introductory information.</p></main>", "https://example.com/"),
        extract_content(
            "<main><p>Purpose-built for startup engineering teams.</p></main>", "https://example.com/solutions"
        ),
        extract_content("<main><p>Company leadership and reporting structure.</p></main>", "https://example.com/team"),
    ]
    context = build_llm_context(pages, max_chars=800)
    assert len(context) <= 800
    assert context.count("[PAGE URL:") == 4
    assert "startup engineering teams" in context
    assert "Company leadership" in context


def test_leadership_cards_preserve_roles_and_bind_icon_links_to_the_correct_person() -> None:
    html = """
    <main><h1>Our leadership</h1>
    <article><h3>Jane Doe</h3><p>Chief Executive Officer</p>
      <a href="https://in.linkedin.com/in/jane-doe"><svg></svg></a></article>
    <article><h3>Ravi Rao</h3><p>Co-Founder</p></article>
    </main>
    """
    url = "https://example.com/team"
    bios = extract_official_bios(html, url)
    assert [(bio.name, bio.linkedin_url) for bio in bios] == [
        ("Jane Doe", "https://www.linkedin.com/in/jane-doe"),
        ("Ravi Rao", None),
    ]
    assert all(bio.quote in extract_content(html, url).text for bio in bios)
    assert not extract_official_bios(html, "https://example.com/customers/story")


def test_press_mention_of_a_company_does_not_prove_employment() -> None:
    html = """<main><h1>Press and media</h1><h3>Jane Doe</h3><p>CEO</p>
    <p>Jane visited the engineering team at Example for a customer interview.</p></main>"""
    assert not extract_official_bios(html, "https://example.com/company/press-media/")


def test_verified_bio_passage_survives_page_and_prompt_budgets() -> None:
    noise = "".join(f"<p>Product features for teams and customers interested in platform {i}.</p>" for i in range(40))
    html = f"""<main><h1>Our leadership</h1>{noise}
    <article><h3>Jane Doe</h3><p>CEO</p></article></main>"""
    page = extract_content(html, "https://example.com/team", max_chars=500)
    assert "Jane Doe CEO" in page.text
    assert "Jane Doe CEO" in build_llm_context([page], max_chars=170)


def test_affiliated_leadership_matches_exact_employer_and_excludes_customer_articles() -> None:
    text = (
        "For support, Jane Doe, General Counsel of Example, Inc., responds to inquiries. "
        "Pat Other, CEO of Example Widgets, spoke at the event."
    )
    bios = extract_affiliated_bios(text, "https://example.com/contact", "Example")
    assert [(bio.name, bio.role, bio.quote) for bio in bios] == [
        ("Jane Doe", "General Counsel", "Jane Doe, General Counsel of Example")
    ]
    assert not extract_affiliated_bios(text, "https://example.com/customers/example-widgets", "Example")
