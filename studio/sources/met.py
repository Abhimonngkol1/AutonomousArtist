"""Metropolitan Museum of Art Open Access API client."""

from dataclasses import dataclass
from urllib.parse import urlencode

from .http import PublicAPIClient, SourceRequestError

MET_API = "https://collectionapi.metmuseum.org/public/collection/v1.1"
MET_LICENSE = "Public Domain (CC0 1.0)"
MAX_OBJECTS_EXAMINED = 25


@dataclass(frozen=True)
class ArtworkSource:
    """Artwork metadata and its image retrieval URL."""

    provider: str
    source_id: str
    title: str
    artist: str | None
    page_url: str
    image_url: str
    license: str


class MetClient:
    """Search and retrieve only Met records explicitly marked public domain."""

    def __init__(self, http: PublicAPIClient):
        self.http = http

    def search(self, query: str, limit: int = 1) -> list[ArtworkSource]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        params = urlencode(
            {
                "q": query.strip() or "painting",
                "hasImages": "true",
                "limit": min(100, max(10, limit * 5)),
            }
        )
        result = self.http.get_json(f"{MET_API}/search?{params}")
        object_ids = result.get("objectIDs") or []
        found: list[ArtworkSource] = []
        # Look at a bounded number of objects so a sparse result stays polite.
        for object_id in object_ids[:MAX_OBJECTS_EXAMINED]:
            if len(found) >= limit:
                break
            try:
                artwork = self.http.get_json(f"{MET_API}/objects/{int(object_id)}")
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
                )
            )
        return found
