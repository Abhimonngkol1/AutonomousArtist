"""Shared record for an open-access artwork found in a museum collection."""

from dataclasses import dataclass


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
    date: str | None = None
    medium: str | None = None

    def catalogue_entry(self) -> dict[str, str]:
        """Return the details a visitor would read on the gallery label."""
        return {
            "title": self.title,
            "artist": self.artist or "unknown artist",
            "date": self.date or "date unknown",
            "medium": self.medium or "medium unknown",
        }
