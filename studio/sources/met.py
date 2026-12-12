"""Metropolitan Museum of Art Open Access API client.

Search moved to the v1.1 endpoint (v1 search was retired in October 2026), but
single object records are still served from v1.
"""

import random
from urllib.parse import urlencode

from .http import PublicAPIClient, SourceRequestError
from .models import ArtworkSource

MET_SEARCH_API = "https://collectionapi.metmuseum.org/public/collection/v1.1"
MET_OBJECT_API = "https://collectionapi.metmuseum.org/public/collection/v1"
MET_LICENSE = "Public Domain (CC0 1.0)"
MAX_OBJECTS_EXAMINED = 25
SEARCH_PAGE_SIZE = 100


class MetClient:
    """Search and retrieve only Met records explicitly marked public domain."""

    def __init__(self, http: PublicAPIClient, rng: random.Random | None = None):
        self.http = http
        # With an rng, results are shuffled so repeated searches show new works.
        self.rng = rng

    def search(self, query: str, limit: int = 1) -> list[ArtworkSource]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        params = urlencode(
            {
                "q": query.strip() or "painting",
                "hasImages": "true",
                "limit": SEARCH_PAGE_SIZE,
            }
        )
        result = self.http.get_json(f"{MET_SEARCH_API}/search?{params}")
        object_ids = list(result.get("objectIDs") or [])
        if self.rng is not None:
            self.rng.shuffle(object_ids)
        found: list[ArtworkSource] = []
        # Look at a bounded number of objects so a sparse result stays polite.
        for object_id in object_ids[:MAX_OBJECTS_EXAMINED]:
            if len(found) >= limit:
                break
            try:
                artwork = self.http.get_json(f"{MET_OBJECT_API}/objects/{int(object_id)}")
            except SourceRequestError as error:
                # The search index lists some objects that no longer exist.
                if error.status_code == 404:
                    continue
                raise
            if artwork.get("isPublicDomain") is not True:
                continue
            image_url = artwork.get("primaryImageSmall") or artwork.get("primaryImage")
            if not isinstance(image_url, str) or not image_url.startswith(
                "https://images.metmuseum.org/"
            ):
                continue
            found.append(
                ArtworkSource(
                    provider="met",
                    source_id=str(artwork["objectID"]),
                    title=str(artwork.get("title") or "Untitled"),
                    artist=artwork.get("artistDisplayName") or None,
                    page_url=f"https://www.metmuseum.org/art/collection/search/{int(object_id)}",
                    image_url=image_url,
                    license=MET_LICENSE,
                    date=str(artwork.get("objectDate") or "") or None,
                    medium=str(artwork.get("medium") or "") or None,
                )
            )
        return found
