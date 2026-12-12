"""Provenance-aware storage for public and local inspiration images."""

import hashlib
import io
import random
import shutil
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError

from ..config import SafetyConfig, SourcesConfig
from ..db import Database
from .artic import ARTIC_LICENSE, ArticClient
from .http import PublicAPIClient, SourceRequestError
from .cma import CMA_IMAGE_HOST, ClevelandClient
from .met import MET_LICENSE, MetClient
from .models import ArtworkSource

ALLOWED_IMAGE_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}
ALLOWED_IMAGE_HOSTS = {
    "met": {"images.metmuseum.org"},
    "artic": {"www.artic.edu"},
    "cma": {CMA_IMAGE_HOST},
}
GALLERY_PROVIDERS = ("met", "cma", "artic")
LOCAL_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class InspirationService:
    """Fetch small batches of open-access images and save provenance."""

    def __init__(
        self,
        project_root: Path,
        db: Database,
        config: SourcesConfig,
        safety: SafetyConfig,
    ):
        self.project_root = project_root.resolve()
        self.db = db
        self.config = config
        self.safety = safety
        self.http = PublicAPIClient(
            user_agent="StudioAutonomousArtist/0.1 (open-access artwork study)",
            timeout_seconds=config.request_timeout_seconds,
        )
        rng = random.Random()
        self.met = MetClient(self.http, rng=rng)
        self.artic = ArticClient(self.http)
        self.cma = ClevelandClient(self.http, rng=rng)
        self.max_image_bytes = int(config.max_image_mb * 1024 * 1024)
        self.source_dir = self.project_root / "data" / "sources"

    @staticmethod
    def _safe_image_format(data: bytes) -> tuple[str, str]:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image_format = image.format or ""
                width, height = image.size
                if width < 1 or height < 1 or width * height > 40_000_000:
                    raise SourceRequestError("Image dimensions exceed the safe limit.")
                image.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise SourceRequestError(f"Downloaded file is not a safe supported image: {error}") from error
        extension = ALLOWED_IMAGE_FORMATS.get(image_format)
        if extension is None:
            raise SourceRequestError(f"Unsupported image format: {image_format or 'unknown'}")
        return image_format, extension

    def _persist_image(
        self,
        provider: str,
        source_id: str,
        title: str,
        artist: str | None,
        page_url: str,
        image_url: str,
        license_name: str,
        image_bytes: bytes,
        metadata: dict[str, object] | None = None,
    ) -> dict[str, object]:
        if self.db.find_source_id(provider, source_id) is not None:
            raise SourceRequestError(f"{provider} artwork {source_id} is already saved.")
        data_dir = self.project_root / "data"
        used_bytes = sum(
            item.stat().st_size
            for item in data_dir.rglob("*")
            if item.is_file()
        ) if data_dir.exists() else 0
        disk_limit_bytes = self.safety.max_disk_gb * 1024**3
        if used_bytes + len(image_bytes) > disk_limit_bytes:
            raise SourceRequestError("Saving this image would exceed the configured disk limit.")
        parsed_url = urlparse(image_url)
        if parsed_url.scheme != "https" or parsed_url.hostname not in ALLOWED_IMAGE_HOSTS[provider]:
            raise SourceRequestError("Artwork image URL is outside the provider's approved host.")
        _, extension = self._safe_image_format(image_bytes)
        self.source_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(f"{provider}:{source_id}".encode("utf-8")).hexdigest()
        destination = self.source_dir / f"{provider}-{digest}{extension}"
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            temporary.write_bytes(image_bytes)
            temporary.replace(destination)
            source_db_id, inserted = self.db.add_source(
                provider=provider,
                source_id=source_id,
                title=title,
                artist=artist,
                url=page_url,
                license_name=license_name,
                local_path=str(destination.relative_to(self.project_root)),
                metadata=metadata,
            )
        except Exception:
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise
        if not inserted:
            destination.unlink(missing_ok=True)
            raise SourceRequestError(f"{provider} artwork {source_id} was already saved.")
        return {
            "id": source_db_id,
            "provider": provider,
            "source_id": source_id,
            "title": title,
            "artist": artist,
            "url": page_url,
            "license": license_name,
            "local_path": str(destination.relative_to(self.project_root)),
            "metadata": metadata or {},
        }

    def _client(self, provider: str):
        clients = {"met": self.met, "cma": self.cma, "artic": self.artic}
        if provider not in clients:
            raise ValueError("provider must be one of: met, cma, artic, local")
        return clients[provider]

    def browse(self, provider: str, query: str, size: int) -> list[ArtworkSource]:
        """Return up to ``size`` public-domain works the studio has not saved yet.

        Only catalogue details are fetched here; images are downloaded later, for
        the works the artist chooses.
        """
        if size < 1:
            raise ValueError("size must be at least 1")
        records = self._client(provider).search(query, limit=size * 2)
        fresh = [
            record
            for record in records
            if self.db.find_source_id(provider, record.source_id) is None
        ]
        return fresh[:size]

    def save_artwork_image(
        self,
        record: ArtworkSource,
        metadata: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Download one chosen work's image and record its provenance."""
        image_bytes, final_url = self.http.get_bytes(
            record.image_url,
            self.max_image_bytes,
            extra_headers={"Accept": "image/jpeg,image/png,image/webp"},
        )
        if urlparse(final_url).hostname not in ALLOWED_IMAGE_HOSTS[record.provider]:
            raise SourceRequestError("Artwork image redirected outside the approved host.")
        details = {"date": record.date, "medium": record.medium, **(metadata or {})}
        return self._persist_image(
            provider=record.provider,
            source_id=record.source_id,
            title=record.title,
            artist=record.artist,
            page_url=record.page_url,
            image_url=record.image_url,
            license_name=record.license,
            image_bytes=image_bytes,
            metadata={key: value for key, value in details.items() if value},
        )

    def _save_provider_images(self, provider: str, query: str, count: int) -> list[dict[str, object]]:
        return [
            self.save_artwork_image(record, {"query": query})
            for record in self.browse(provider, query, count)
        ]

    def _save_local_images(self, count: int) -> list[dict[str, object]]:
        configured_dir = Path(self.config.local_inspiration_dir)
        inspiration_dir = (
            configured_dir
            if configured_dir.is_absolute()
            else self.project_root / configured_dir
        ).resolve()
        try:
            inspiration_dir.relative_to(self.project_root)
        except ValueError as error:
            raise ValueError("Local inspiration directory must be inside the project.") from error
        if not inspiration_dir.is_dir():
            raise FileNotFoundError(
                f"Local inspiration folder not found: {inspiration_dir}. "
                "Create it and add supported image files, or choose provider met/artic."
            )
        saved: list[dict[str, object]] = []
        for source_path in sorted(inspiration_dir.iterdir()):
            if len(saved) >= count:
                break
            if not source_path.is_file() or source_path.suffix.lower() not in LOCAL_IMAGE_EXTENSIONS:
                continue
            source_path = source_path.resolve()
            try:
                source_path.relative_to(inspiration_dir)
            except ValueError:
                continue
            if source_path.stat().st_size > self.max_image_bytes:
                continue
            image_bytes = source_path.read_bytes()
            try:
                _, extension = self._safe_image_format(image_bytes)
            except SourceRequestError:
                continue
            source_id = hashlib.sha256(image_bytes).hexdigest()
            if self.db.find_source_id("local", source_id) is not None:
                continue
            title = source_path.stem[:200] or "Local inspiration"
            self.source_dir.mkdir(parents=True, exist_ok=True)
            destination = self.source_dir / f"local-{source_id}{extension}"
            data_dir = self.project_root / "data"
            used_bytes = sum(
                item.stat().st_size
                for item in data_dir.rglob("*")
                if item.is_file()
            )
            disk_limit_bytes = self.safety.max_disk_gb * 1024**3
            if used_bytes + len(image_bytes) > disk_limit_bytes:
                raise SourceRequestError(
                    "Saving this image would exceed the configured disk limit."
                )
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            try:
                shutil.copyfile(source_path, temporary)
                temporary.replace(destination)
                source_db_id, inserted = self.db.add_source(
                    provider="local",
                    source_id=source_id,
                    title=title,
                    artist=None,
                    url=source_path.as_uri(),
                    license_name="User-provided local image; rights not verified",
                    local_path=str(destination.relative_to(self.project_root)),
                )
            except Exception:
                temporary.unlink(missing_ok=True)
                destination.unlink(missing_ok=True)
                raise
            if inserted:
                saved.append(
                    {
                        "id": source_db_id,
                        "provider": "local",
                        "source_id": source_id,
                        "title": title,
                        "artist": None,
                        "url": source_path.as_uri(),
                        "license": "User-provided local image; rights not verified",
                        "local_path": str(destination.relative_to(self.project_root)),
                    }
                )
            else:
                destination.unlink(missing_ok=True)
        return saved

    def seek(self, provider: str, query: str, count: int) -> list[dict[str, object]]:
        """Fetch and persist no more than the configured maximum number of images."""
        if count < 1:
            raise ValueError("count must be at least 1")
        count = min(count, self.config.max_items_per_seek)
        if provider == "local":
            return self._save_local_images(count)
        if provider in GALLERY_PROVIDERS:
            return self._save_provider_images(provider, query, count)
        raise ValueError("provider must be one of: met, cma, artic, local")
