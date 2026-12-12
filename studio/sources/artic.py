"""Art Institute of Chicago Open Access API client."""

from urllib.parse import urlencode, urlsplit

from .models import ArtworkSource
from .http import PublicAPIClient, SourceRequestError

ARTIC_API = "https://api.artic.edu/api/v1"
ARTIC_LICENSE = "Public Domain (CC0)"



class ArticClient:
    """Search AIC records filtered to works explicitly marked public domain."""

    def __init__(self, http: PublicAPIClient):
        self.http = http

    def search(self, query: str, limit: int = 1) -> list[ArtworkSource]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        params = urlencode(
            {
                "q": query.strip() or "painting",
                "query[term][is_public_domain]": "true",
                "limit": min(100, max(10, limit * 5)),
                "fields": "id,title,artist_title,image_id,is_public_domain",
            }
        )
        try:
            result = self.http.get_json(f"{ARTIC_API}/artworks/search?{params}")
        except SourceRequestError as error:
            if error.status_code == 403:
                raise SourceRequestError(
                    "The Art Institute of Chicago currently blocks automated access with a "
                    "browser check. Use provider 'met' or 'cma' instead.",
                    status_code=403,
                ) from error
            raise
        artworks = result.get("data") or []
        found: list[ArtworkSource] = []
        iiif_url: str | None = None
        for artwork in artworks:
            if len(found) >= limit:
                break
            if artwork.get("is_public_domain") is not True:
                continue
            image_id = artwork.get("image_id")
            if not isinstance(image_id, str) or not image_id:
                continue
            if iiif_url is None:
                config = self.http.get_json(f"{ARTIC_API}/config")
                config_data = config.get("config")
                candidate = config_data.get("iiif_url") if isinstance(config_data, dict) else None
                parsed_candidate = urlsplit(candidate) if isinstance(candidate, str) else None
                if (
                    parsed_candidate is None
                    or parsed_candidate.scheme != "https"
                    or parsed_candidate.netloc != "www.artic.edu"
                    or parsed_candidate.path.rstrip("/") != "/iiif/2"
                    or parsed_candidate.query
                    or parsed_candidate.fragment
                ):
                    raise SourceRequestError("AIC API returned an invalid IIIF image endpoint.")
                iiif_url = candidate.rstrip("/")
            artwork_id = int(artwork["id"])
            found.append(
                ArtworkSource(
                    provider="artic",
                    source_id=str(artwork_id),
                    title=str(artwork.get("title") or "Untitled"),
                    artist=artwork.get("artist_title") or None,
                    page_url=f"https://www.artic.edu/artworks/{artwork_id}",
                    image_url=f"{iiif_url}/{image_id}/full/843,/0/default.jpg",
                    license=ARTIC_LICENSE,
                )
            )
        return found
