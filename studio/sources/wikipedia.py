"""Polite Wikipedia search and article-summary client."""

import re
from dataclasses import dataclass
from urllib.parse import quote, urlencode

from .http import PublicAPIClient, SourceRequestError


@dataclass(frozen=True)
class ResearchSource:
    """Wikipedia page summary and attribution details."""

    page_id: str
    title: str
    url: str
    extract: str
    license: str = "CC BY-SA 4.0 (Wikipedia; attribution required)"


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

    def search(self, query: str) -> ResearchSource:
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Wikipedia query must not be empty.")
        search_url = (
            f"{self.host}/w/rest.php/v1/search/page?"
            f"{urlencode({'q': normalized_query, 'limit': 5})}"
        )
        search_result = self.http.get_json(search_url)
        pages = search_result.get("pages")
        if not isinstance(pages, list) or not pages:
            raise SourceRequestError(f"Wikipedia found no pages for {normalized_query!r}.")
        page = pages[0]
        title = page.get("title")
        page_id = page.get("id")
        if not isinstance(title, str) or not isinstance(page_id, (int, str)):
            raise SourceRequestError("Wikipedia search returned an invalid page record.")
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
            page_id=str(page_id),
            title=title,
            url=canonical_url,
            extract=extract[:12000],
        )
