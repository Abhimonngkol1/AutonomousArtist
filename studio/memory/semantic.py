"""Semantic memory backends for offline testing and Chroma persistence."""

import gc
import re
import uuid
from pathlib import Path
from typing import Any, Protocol

from ..db import Database
from ..textsim import similarity

TOKEN_PATTERN = re.compile(r"[a-z0-9']+", re.IGNORECASE)


class SemanticMemory(Protocol):
    """Interface for storing and retrieving durable memories."""

    def add(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        """Store one memory."""

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Return the most relevant memories."""


class ImageIndex(Protocol):
    """Interface for persisting image feature vectors."""

    def add(
        self,
        image_id: str,
        embedding: list[float],
        document: str,
        metadata: dict[str, str],
    ) -> None:
        """Store an image vector and its provenance."""


# Memories sharing this much of their wording with a recent one are not stored again.
DUPLICATE_SIMILARITY = 0.8
DUPLICATE_LOOKBACK = 200


class StubSemanticMemory:
    """Persistent lexical retrieval backend requiring no model dependencies."""

    def __init__(self, db: Database):
        self.db = db

    def add(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        normalized = text.strip()
        if not normalized:
            raise ValueError("Memory text must not be empty")
        recent = self.db.all_memories()[-DUPLICATE_LOOKBACK:]
        if any(similarity(normalized, item["text"]) >= DUPLICATE_SIMILARITY for item in recent):
            return  # an almost identical memory already exists
        self.db.add_memory(normalized, metadata)

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if k < 1:
            raise ValueError("Memory result limit must be at least 1")
        terms = set(TOKEN_PATTERN.findall(query.casefold()))
        if not terms:
            return []
        ranked: list[tuple[float, dict[str, Any]]] = []
        for item in self.db.all_memories():
            memory_terms = set(TOKEN_PATTERN.findall(item["text"].casefold()))
            overlap = len(terms & memory_terms)
            if overlap:
                score = overlap / (len(terms) * len(memory_terms)) ** 0.5
                ranked.append((score, item))
        ranked.sort(key=lambda result: result[0], reverse=True)
        return [
            {
                "text": item["text"],
                "metadata": item["metadata"],
                "score": score,
            }
            for score, item in ranked[:k]
        ]


class ChromaSemanticMemory:
    """Chroma collection using CPU Sentence Transformers embeddings."""

    def __init__(self, persist_dir: Path, embedding_model: str):
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Chroma memory requires the optional Phase 1 dependencies. "
                "Install with `python -m pip install -e \".[phase1]\"`."
            ) from error
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(name="memories")
        self._embedding_model_name = embedding_model
        self._sentence_transformer = SentenceTransformer

    def add(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        normalized = text.strip()
        if not normalized:
            raise ValueError("Memory text must not be empty")
        model = self._sentence_transformer(self._embedding_model_name, device="cpu")
        try:
            embedding = model.encode([normalized]).tolist()[0]
        finally:
            del model
            gc.collect()
        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[normalized],
            metadatas=[metadata or {}],
            embeddings=[embedding],
        )

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if k < 1:
            raise ValueError("Memory result limit must be at least 1")
        model = self._sentence_transformer(self._embedding_model_name, device="cpu")
        try:
            embedding = model.encode([query]).tolist()[0]
        finally:
            del model
            gc.collect()
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        return [
            {
                "text": document,
                "metadata": metadata or {},
                "score": 1.0 - float(distance),
            }
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]


class ChromaImageIndex:
    """Chroma collection for externally computed image vectors."""

    def __init__(self, persist_dir: Path):
        try:
            import chromadb
        except ImportError as error:
            raise RuntimeError(
                "Chroma image storage requires the optional Phase 1 dependencies. "
                'Install with `python -m pip install -e ".[phase1]"`.'
            ) from error
        persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = client.get_or_create_collection(
            name="images",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def add(
        self,
        image_id: str,
        embedding: list[float],
        document: str,
        metadata: dict[str, str],
    ) -> None:
        self._collection.upsert(
            ids=[image_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )


def create_memory(
    backend: str,
    db: Database,
    persist_dir: Path,
    embedding_model: str,
) -> SemanticMemory:
    """Create the configured persistent memory implementation."""
    if backend == "stub":
        return StubSemanticMemory(db)
    if backend == "chroma":
        return ChromaSemanticMemory(persist_dir, embedding_model)
    raise ValueError(f"Unknown semantic memory backend: {backend}")


def create_image_index(
    backend: str,
    persist_dir: Path,
) -> ImageIndex | None:
    """Use Chroma's images collection when Chroma memory is enabled."""
    if backend == "stub":
        return None
    if backend == "chroma":
        return ChromaImageIndex(persist_dir)
    raise ValueError(f"Unknown semantic memory backend: {backend}")
