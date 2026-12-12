"""Cleveland Museum of Art Open Access API client (CC0 works only)."""

import random
from urllib.parse import urlencode, urlsplit

from .http import PublicAPIClient
from .models import ArtworkSource

CMA_API = "https://openaccess-api.clevelandart.org/api/artworks/"
CMA_LICENSE = "CC0 1.0 (Cleveland Museum of Art Open Access)"
CMA_IMAGE_HOST = "openaccess-cdn.clevelandart.org"
SEARCH_PAGE_SIZE = 40


class ClevelandClient:
    """Search Cleveland Museum of Art records marked CC0 that have a web image."""

    def __init__(self, http: PublicAPIClient, rng: random.Random | None = None):
        self.http = http
        self.rng = rng

    def search(self, query: str, limit: int = 1) -> list[ArtworkSource]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        params = urlencode(
            {
                "q": query.strip() or "painting",
                "cc0": "1",
                "has_image": "1",
                "limit": SEARCH_PAGE_SIZE,
                "fields": "id,title,creators,creation_date,technique,images,"
                "share_license_status,url",
            }
        )
        result = self.http.get_json(f"{CMA_API}?{params}")
        records = list(result.get("data") or [])
        if self.rng is not None:
            self.rng.shuffle(records)
        found: list[ArtworkSource] = []
        for record in records:
            if len(found) >= limit:
                break
            if record.get("share_license_status") != "CC0":
                continue
            web = ((record.get("images") or {}).get("web") or {})
            image_url = web.get("url")
            if not isinstance(image_url, str):
                continue
            parsed = urlsplit(image_url)
            if parsed.scheme != "https" or parsed.hostname != CMA_IMAGE_HOST:
                continue
            creators = record.get("creators") or []
            artist = None
            if creators and isinstance(creators[0], dict):
                artist = creators[0].get("description") or None
            page_url = record.get("url")
            if not isinstance(page_url, str) or not page_url.startswith("https://clevelandart.org/"):
                page_url = f"https://clevelandart.org/art/{record.get('id')}"
            found.append(
                ArtworkSource(
                    provider="cma",
                    source_id=str(record["id"]),
                    title=str(record.get("title") or "Untitled"),
                    artist=artist,
                    page_url=page_url,
                    image_url=image_url,
                    license=CMA_LICENSE,
                    date=str(record.get("creation_date") or "") or None,
                    medium=str(record.get("technique") or "") or None,
                )
            )
        return found
