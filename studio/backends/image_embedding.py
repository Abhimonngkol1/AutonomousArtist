"""CPU image embeddings with a dependency-free pixel-grid fallback."""

import gc
from pathlib import Path
from typing import Protocol

from ..config import ImageEmbeddingConfig


class ImageEmbedder(Protocol):
    """Image-to-vector interface for studying and comparing artworks."""

    @property
    def model_name(self) -> str:
        """Name of the embedding implementation."""

    def embed(self, image_path: Path) -> list[float]:
        """Return a normalized feature vector for an image."""


class PixelGridEmbedder:
    """Small RGB grid feature vector: a free, model-free stand-in for OpenCLIP.

    Values are centred on mid-grey before normalising. Raw pixel values are all
    positive, so their cosine similarity is high for almost any two pictures (a
    plain red canvas scored only 0.31 novelty against a teal artwork); centred,
    identical pictures still score 0 and unrelated ones close to 1.
    """

    @property
    def model_name(self) -> str:
        # Renamed when centring was added, so older raw vectors are never mixed in.
        return "rgb-grid-8x8-centred"

    def embed(self, image_path: Path) -> list[float]:
        from PIL import Image

        with Image.open(image_path) as image:
            resized = image.convert("RGB").resize((8, 8))
            values = [value / 255.0 - 0.5 for pixel in resized.getdata() for value in pixel]
        magnitude = sum(value * value for value in values) ** 0.5
        if magnitude:
            return [value / magnitude for value in values]
        return values


class OpenCLIPEmbedder:
    """OpenCLIP image features computed on CPU and released after each image."""

    def __init__(self, model: str, pretrained: str):
        self.model = model
        self.pretrained = pretrained

    @property
    def model_name(self) -> str:
        return f"open_clip:{self.model}:{self.pretrained}"

    def embed(self, image_path: Path) -> list[float]:
        try:
            import open_clip
            import torch
            from PIL import Image
        except ImportError as error:
            raise RuntimeError(
                "OpenCLIP embeddings require the optional Phase 2 dependency. "
                'Install with `python -m pip install -e ".[phase2]"`.'
            ) from error

        model = None
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model,
                pretrained=self.pretrained,
                device="cpu",
            )
            model.eval()
            with Image.open(image_path) as image:
                tensor = preprocess(image.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                features = model.encode_image(tensor)
                features = features / features.norm(dim=-1, keepdim=True)
            return features[0].cpu().tolist()
        finally:
            if model is not None:
                del model
            gc.collect()


def create_image_embedder(config: ImageEmbeddingConfig) -> ImageEmbedder:
    """Construct the configured image embedding implementation."""
    if config.backend == "stub":
        return PixelGridEmbedder()
    if config.backend == "open_clip":
        return OpenCLIPEmbedder(config.model, config.pretrained)
    raise ValueError(f"Unknown image embedding backend: {config.backend}")
