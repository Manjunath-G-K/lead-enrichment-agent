from app.discovery import discover_internal_links


def test_internal_link_discovery_prioritizes_relevant_pages_and_deduplicates() -> None:
    html = """
    <nav><a href='/about?utm_source=nav'>About</a></nav>
    <main>
      <a href='https://example.com/team'>Leadership team</a>
      <a href='/about?utm_campaign=x'>About us</a>
      <a href='/about'>About again</a>
      <a href='/careers'>Careers</a>
      <a href='/blog/archive'>Blog archive</a>
      <a href='https://other.example.net/contact'>External</a>
    </main>
    """
    links = discover_internal_links(html, "https://example.com/", "example.com", limit=10)
    urls = [item.url for item in links]
    assert urls.count("https://example.com/about") == 1
    assert "https://example.com/team" in urls
    assert all("careers" not in url and "blog" not in url for url in urls)
    assert links[0].score >= links[-1].score


def test_press_hub_and_audience_page_rank_ahead_of_customer_stories() -> None:
    html = """
    <a href='/customers/one'>Customers</a><a href='/company/press-media/'>Press and media</a>
    <a href='/solutions/startups'>Startups</a><a href='/press/releases/unrelated'>Press release</a>
    """
    links = discover_internal_links(html, "https://example.com/", "example.com")
    assert [link.url.split("example.com")[1] for link in links] == [
        "/company/press-media/",
        "/solutions/startups",
        "/customers/one",
    ]
