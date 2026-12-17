"""Polite Wikipedia search and article-summary client."""

import re
from collections.abc import Collection
from dataclasses import dataclass
from urllib.parse import quote, urlencode

from .http import PublicAPIClient, SourceRequestError


@dataclass(frozen=True)
class ResearchSource:
    """A researched page's text and attribution (Wikipedia, or a web page)."""

    page_id: str
    title: str
    url: str
    extract: str
    license: str = "CC BY-SA 4.0 (Wikipedia; attribution required)"
    provider: str = "wikipedia"


@dataclass(frozen=True)
class SearchCandidate:
    """One Wikipedia search result before its summary is fetched."""

    page_id: str
    title: str
    description: str


class AlreadyResearchedError(SourceRequestError):
    """Every search result is a page the studio has already researched."""

    def __init__(self, query: str, titles: list[str]):
        super().__init__(
            f"Every Wikipedia result for {query!r} was already researched: "
            + ", ".join(titles[:5])
        )
        self.query = query
        self.titles = titles


class WikipediaClient:
    """Search Wikipedia and fetch a page summary using read-only REST APIs."""

    def __init__(
        self,
        http: PublicAPIClient,
        language: str = "en",
    ):
        if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]+)?", language):
            raise ValueError("Invalid Wikipedia language code.")
        self.http = http
        self.language = language
        self.host = f"https://{language}.wikipedia.org"

    def candidates(
        self, query: str, skip_page_ids: Collection[str] = (), limit: int = 8
    ) -> list[SearchCandidate]:
        """Search results not in ``skip_page_ids``, with Wikipedia's one-line descriptions.

        Raises AlreadyResearchedError when every result is already known.
        """
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Wikipedia query must not be empty.")
        search_url = (
            f"{self.host}/w/rest.php/v1/search/page?"
            f"{urlencode({'q': normalized_query, 'limit': limit})}"
        )
        pages = self.http.get_json(search_url).get("pages")
        if not isinstance(pages, list) or not pages:
            raise SourceRequestError(f"Wikipedia found no pages for {normalized_query!r}.")
        skip = {str(page_id) for page_id in skip_page_ids}
        found: list[SearchCandidate] = []
        known_titles: list[str] = []
        for page in pages:
            if not isinstance(page, dict):
                continue
            title, page_id = page.get("title"), page.get("id")
            if not isinstance(title, str) or not isinstance(page_id, (int, str)):
                continue
            if str(page_id) in skip:
                known_titles.append(title)
                continue
            description = page.get("description")
            found.append(
                SearchCandidate(
                    page_id=str(page_id),
                    title=title,
                    description=description if isinstance(description, str) else "",
                )
            )
        if not found:
            if known_titles:
                raise AlreadyResearchedError(normalized_query, known_titles)
            raise SourceRequestError("Wikipedia search returned no valid page records.")
        return found

    def fetch(self, candidate: SearchCandidate) -> ResearchSource:
        """Fetch the summary of one search result."""
        title = candidate.title
        summary_url = (
            f"{self.host}/api/rest_v1/page/summary/{quote(title.replace(' ', '_'), safe='')}"
        )
        summary = self.http.get_json(summary_url)
        extract = summary.get("extract")
        if not isinstance(extract, str) or not extract.strip():
            raise SourceRequestError(f"Wikipedia page {title!r} has no readable summary.")
        canonical_url = summary.get("content_urls", {}).get("desktop", {}).get("page")
        if not isinstance(canonical_url, str) or not canonical_url.startswith(
            f"{self.host}/wiki/"
        ):
            canonical_url = f"{self.host}/wiki/{quote(title.replace(' ', '_'), safe='')}"
        return ResearchSource(
            page_id=candidate.page_id,
            title=title,
            url=canonical_url,
            extract=extract[:12000],
        )

    def search(self, query: str, skip_page_ids: Collection[str] = ()) -> ResearchSource:
        """Fetch the top search result not in ``skip_page_ids``."""
        return self.fetch(self.candidates(query, skip_page_ids)[0])
