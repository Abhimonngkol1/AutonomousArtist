"""Research on the open web, with Wikipedia as the fallback (no real network here)."""

import json
from pathlib import Path
from urllib.parse import quote

import pytest
from test_phase4 import ScriptedLLM, last_event, make_scheduler, studio_root  # noqa: F401

from studio.sources.http import SourceRequestError
from studio.sources.web import WebFirstClient, WebResearchClient
from studio.sources.wikipedia import SearchCandidate

ARTICLE = (
    "<html><head><title>Hatching and crosshatching | An ink guide</title>"
    "<script>var tracking = 'ignore me';</script></head><body>"
    "<nav><li>Home page link that is long enough to count as a sentence here</li></nav>"
    + "".join(
        f"<p>Hatching builds tone from parallel lines; paragraph {n} explains how spacing "
        "and pressure change the value of a passage.</p>"
        for n in range(8)
    )
    + "</body></html>"
)


def result(url: str, title: str, snippet: str = "About hatching lines in ink.") -> str:
    return (
        f'<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg={quote(url, safe="")}&amp;rut=x">'
        f'{title}</a><a class="result__snippet" href="#">{snippet}</a>'
    )


SEARCH = "<html><body>" + "".join([
    '<a class="result__a" href="https://duckduckgo.com/y.js?ad=1">An advert</a>',
    result("https://www.youtube.com/watch?v=1", "Hatching video"),
    result("https://ink.example/hatching", "Hatching and crosshatching guide"),
    result("https://blog.example/hatching-tone", "Hatching for tone"),
    result("http://plain.example/hatching", "Hatching without https"),
]) + "</body></html>"


class FakeWeb:
    user_agent = "StudioAutonomousArtist/0.1 (local art research)"

    def __init__(self, pages: dict[str, str], robots: str = ""):
        self.pages = {"search": SEARCH, **pages}
        self.robots = robots
        self.fetched: list[str] = []

    def get_bytes(self, url: str, max_bytes: int, extra_headers=None):
        self.fetched.append(url)
        if url.endswith("/robots.txt"):
            return self.robots.encode(), url
        if url.startswith("https://html.duckduckgo.com/"):
            return self.pages["search"].encode(), url
        if url in self.pages:
            return self.pages[url].encode(), url
        raise SourceRequestError(f"Source returned HTTP 404 for {url}.", status_code=404)


def test_search_keeps_readable_https_results_and_skips_ads_video_and_known_pages() -> None:
    client = WebResearchClient(FakeWeb({}))
    found = client.candidates("hatching", skip_page_ids={"https://blog.example/hatching-tone"})
    assert [c.page_id for c in found] == ["https://ink.example/hatching"]
    assert found[0].title == "Hatching and crosshatching guide"
    assert found[0].description == "About hatching lines in ink."


def test_a_page_is_read_as_its_article_text() -> None:
    web = FakeWeb({"https://ink.example/hatching": ARTICLE})
    source = WebResearchClient(web).fetch(SearchCandidate("https://ink.example/hatching", "Guide", ""))
    assert source.title == "Hatching and crosshatching | An ink guide"
    assert source.provider == "web" and source.url == "https://ink.example/hatching"
    assert "parallel lines" in source.extract
    assert "tracking" not in source.extract and "Home page" not in source.extract


def test_robots_txt_and_thin_pages_are_respected() -> None:
    page = SearchCandidate("https://ink.example/hatching", "Guide", "")
    blocked = WebResearchClient(FakeWeb({page.page_id: ARTICLE}, robots="User-agent: *\nDisallow: /"))
    with pytest.raises(SourceRequestError, match="robots"):
        blocked.fetch(page)
    thin = WebResearchClient(FakeWeb({page.page_id: "<p>Too short to learn from.</p>"}))
    with pytest.raises(SourceRequestError, match="too little readable text"):
        thin.fetch(page)


def test_a_blocked_search_falls_back_to_wikipedia() -> None:
    web = FakeWeb({"search": "<html><div class='anomaly-modal'>bot check</div></html>"})
    with pytest.raises(SourceRequestError, match="DuckDuckGo blocked"):
        WebResearchClient(web).candidates("hatching")

    class Wikipedia:
        def candidates(self, query, skip_page_ids=(), limit=8):
            return [SearchCandidate("7", "Hatching", "drawing technique")]

    client = WebFirstClient(WebResearchClient(web), Wikipedia())
    assert [c.title for c in client.candidates("hatching")] == ["Hatching"]
    assert "DuckDuckGo blocked" in client.last_web_error  # recorded with the research


def test_research_goes_deeper_into_a_covered_topic_on_the_web(studio_root: Path) -> None:
    pages = {"https://ink.example/hatching": ARTICLE, "https://blog.example/hatching-tone": ARTICLE}
    web = FakeWeb(pages)
    llm = ScriptedLLM({"research_pick": json.dumps({"index": 0, "why": "It is about hatching."})})
    scheduler = make_scheduler(studio_root, llm)
    client = WebFirstClient(WebResearchClient(web), None)
    scheduler._get_research_client = lambda: client

    scheduler.run_tick(force_action="research", action_params={"query": "hatching"})
    first = last_event(scheduler)
    assert first["status"] == "ok", first["error"] or first["result"]["summary"]
    assert "using the web" in first["result"]["summary"]

    # Covered already, but the web has another page on it, so the visit is not wasted.
    scheduler.run_tick(force_action="research", action_params={"query": "hatching"})
    second = last_event(scheduler)
    assert second["status"] == "ok", second["error"] or second["result"]["summary"]
    assert {s["provider"] for s in scheduler.db.research_sources()} == {"web"}
    assert {s["url"] for s in scheduler.db.research_sources()} == set(pages)


def test_a_topic_that_found_nothing_is_not_searched_again(studio_root: Path) -> None:
    web = FakeWeb({"https://ink.example/hatching": ARTICLE})
    llm = ScriptedLLM({"research_pick": json.dumps({"index": None, "why": "Nothing is about it."})})
    scheduler = make_scheduler(studio_root, llm)
    client = WebFirstClient(WebResearchClient(web), None)
    scheduler._get_research_client = lambda: client
    topic = "unconventional materials in abstract art"

    scheduler.run_tick(force_action="research", action_params={"query": topic})
    assert last_event(scheduler)["status"] == "skipped"
    searches = sum(url.startswith("https://html.duckduckgo.com/") for url in web.fetched)

    # The web skips the "covered" check, but a topic that came up empty stays empty.
    scheduler.run_tick(force_action="research", action_params={"query": topic})
    again = last_event(scheduler)
    assert again["status"] == "skipped"
    assert "found nothing when I tried it before" in again["result"]["summary"]
    searched_for_it = [
        url for url in web.fetched[searches:] if quote(topic.split()[0]) in url
    ]
    assert searched_for_it == []


def test_when_wikipedia_fails_too_its_error_is_reported() -> None:
    from studio.sources.http import NetworkUnavailableError

    web = FakeWeb({"search": "<html><div class='anomaly-modal'>bot check</div></html>"})

    class Offline:
        def candidates(self, query, skip_page_ids=(), limit=8):
            raise NetworkUnavailableError("Could not reach en.wikipedia.org (is the internet down?)")

    client = WebFirstClient(WebResearchClient(web), Offline())
    with pytest.raises(NetworkUnavailableError):  # seen as an outage, not as the bot check
        client.candidates("hatching")
    assert "DuckDuckGo blocked" in client.last_web_error
