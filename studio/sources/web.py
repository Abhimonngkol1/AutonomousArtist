"""Research on the open web: DuckDuckGo's plain HTML results, then one page's text.

Wikipedia has one page per topic, so a topic the artist keeps returning to was
soon "covered" and the visit wasted. The web has many pages on each topic, so the
artist can go deeper instead. Only the standard library is used: DuckDuckGo's
HTML results page needs no account or key, and pages are read with html.parser.

It is polite and careful: HTTPS only, the site's robots.txt is respected, pages
are size-limited, and video and social sites (little readable text) are skipped.
A page's text is untrusted reference material, quoted like Wikipedia's, and its
rights are not verified: the artist learns from it and never copies it.

If DuckDuckGo cannot be reached or changes its page, research falls back to
Wikipedia (see ``WebFirstClient``).
"""

from collections.abc import Collection
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, urlparse
from urllib.robotparser import RobotFileParser

from .http import PublicAPIClient, SourceRequestError
from .wikipedia import AlreadyResearchedError, ResearchSource, SearchCandidate

SEARCH_URL = "https://html.duckduckgo.com/html/?q="
WEB_LICENSE = "Rights not verified (web page): learned from, never copied"
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_EXTRACT_CHARS = 12000
MIN_EXTRACT_CHARS = 400
# Sites with little readable text for a summary, or that refuse automated reading.
SKIPPED_SITES = (
    "youtube.com", "youtu.be", "facebook.com", "instagram.com", "tiktok.com", "x.com",
    "twitter.com", "pinterest.", "amazon.", "ebay.", "etsy.com", "linkedin.com", "vimeo.com",
)
HTML_ACCEPT = {"Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1"}


class _SearchResults(HTMLParser):
    """Collect (url, title, snippet) from DuckDuckGo's HTML results page."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._field: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "result__a" in classes:
            url = _result_url(attributes.get("href") or "")
            self.results.append({"url": url or "", "title": "", "snippet": ""})
            self._field = "title"
        elif "result__snippet" in classes and self.results:
            self._field = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field and self.results:
            self.results[-1][self._field] += data


def _result_url(href: str) -> str | None:
    """The real address behind DuckDuckGo's redirect link (ads have none)."""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com"):
        target = parse_qs(parsed.query).get("uddg", [None])[0]
        return target
    return href or None


class _PageText(HTMLParser):
    """The readable text of a page: its title, headings, paragraphs and list items."""

    SKIPPED = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form"}
    BLOCKS = {"p", "h1", "h2", "h3", "h4", "li", "blockquote", "figcaption"}

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.blocks: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self._current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIPPED:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCKS and not self._skip_depth:
            self._current = []

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIPPED and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCKS and self._current is not None:
            text = " ".join("".join(self._current).split())
            if len(text) >= 30:  # menus and buttons are shorter than a sentence
                self.blocks.append(text)
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._current is not None and not self._skip_depth:
            self._current.append(data)


def _skipped_site(url: str) -> bool:
    host = urlparse(url).netloc.casefold()
    return any(site in host for site in SKIPPED_SITES)


class WebResearchClient:
    """Search the web and read one page, with the same calls as WikipediaClient."""

    provider = "web"

    def __init__(self, http: PublicAPIClient):
        self.http = http
        self._robots: dict[str, RobotFileParser] = {}

    def candidates(
        self, query: str, skip_page_ids: Collection[str] = (), limit: int = 8
    ) -> list[SearchCandidate]:
        """Readable results not yet researched (a page's id is its address)."""
        normalized = " ".join(query.split())
        if not normalized:
            raise ValueError("Web search query must not be empty.")
        body, _ = self.http.get_bytes(
            SEARCH_URL + quote_plus(normalized), max_bytes=MAX_PAGE_BYTES, extra_headers=HTML_ACCEPT
        )
        page = body.decode("utf-8", errors="replace")
        if "anomaly" in page and "result__a" not in page:
            # Its bot check: it allows a few searches, then asks for a pause.
            raise SourceRequestError("DuckDuckGo blocked the search (bot check); try again later.")
        parser = _SearchResults()
        parser.feed(page)
        skip = set(skip_page_ids)
        found: list[SearchCandidate] = []
        known: list[str] = []
        for result in parser.results:
            url, title = result["url"], " ".join(result["title"].split())
            if not url.startswith("https://") or not title or _skipped_site(url):
                continue
            if url in skip:
                known.append(title)
                continue
            found.append(
                SearchCandidate(
                    page_id=url,
                    title=title[:200],
                    description=" ".join(result["snippet"].split())[:300],
                )
            )
            if len(found) >= limit:
                break
        if not found:
            if known:
                raise AlreadyResearchedError(normalized, known)
            raise SourceRequestError(f"The web search found no readable pages for {normalized!r}.")
        return found

    def _allowed(self, url: str) -> bool:
        """Whether the site's robots.txt lets this client read the page."""
        parsed = urlparse(url)
        host = parsed.netloc
        if host not in self._robots:
            robots = RobotFileParser()
            try:
                body, _ = self.http.get_bytes(
                    f"https://{host}/robots.txt", max_bytes=512 * 1024,
                    extra_headers={"Accept": "text/plain"},
                )
                robots.parse(body.decode("utf-8", errors="replace").splitlines())
            except SourceRequestError:
                robots.parse([])  # no robots.txt (or unreadable): nothing is disallowed
            self._robots[host] = robots
        return self._robots[host].can_fetch(self.http.user_agent, url)

    def fetch(self, candidate: SearchCandidate) -> ResearchSource:
        """Read one result page's text."""
        url = candidate.page_id
        if not self._allowed(url):
            raise SourceRequestError(f"{urlparse(url).netloc} asks robots not to read {url}.")
        body, final_url = self.http.get_bytes(url, max_bytes=MAX_PAGE_BYTES, extra_headers=HTML_ACCEPT)
        parser = _PageText()
        parser.feed(body.decode("utf-8", errors="replace"))
        extract = "\n".join(parser.blocks)
        if len(extract) < MIN_EXTRACT_CHARS:
            raise SourceRequestError(f"{url} has too little readable text.")
        title = " ".join(parser.title.split()) or candidate.title
        return ResearchSource(
            page_id=url,
            title=title[:200],
            url=final_url if final_url.startswith("https://") else url,
            extract=extract[:MAX_EXTRACT_CHARS],
            license=WEB_LICENSE,
            provider="web",
        )


class WebFirstClient:
    """The web first; Wikipedia when the web search fails or has nothing new.

    ``deep_topics`` tells research that a topic covered before is still worth a
    search: the web has other pages on it.
    """

    deep_topics = True

    def __init__(self, web: WebResearchClient, wikipedia):
        self.web = web
        self.wikipedia = wikipedia
        # Why the last web search failed, if it did: research records it, so the
        # watchdog can see when the web is never reached (DuckDuckGo's bot check).
        self.last_web_error: str | None = None

    def candidates(self, query: str, skip_page_ids: Collection[str] = (), limit: int = 8):
        self.last_web_error = None
        try:
            return self.web.candidates(query, skip_page_ids, limit)
        except SourceRequestError as web_error:
            self.last_web_error = str(web_error)[:300]
            # When Wikipedia fails too, its error is the one to report: it says
            # whether the internet is down (the web error would always blame the
            # bot check, and an outage would not be seen as one).
            return self.wikipedia.candidates(query, skip_page_ids, limit)

    def fetch(self, candidate: SearchCandidate) -> ResearchSource:
        if candidate.page_id.startswith("https://"):
            return self.web.fetch(candidate)
        return self.wikipedia.fetch(candidate)
