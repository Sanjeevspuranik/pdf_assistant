"""Embedding provider protocol and exact-result cache."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from .logging import stage

logger = logging.getLogger("pdf_assistant.embedding")


class EmbeddingProvider(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class HuggingFaceEmbeddingProvider:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        from langchain_huggingface import HuggingFaceEmbeddings

        self.model_name = model_name
        self._embeddings = HuggingFaceEmbeddings(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)


class EmbeddingCache:
    def __init__(
        self,
        db_path: str | Path,
        model_name: str,
        normalization_version: str = "1",
    ) -> None:
        self.model_name = model_name
        self.normalization_version = normalization_version
        path = Path(db_path)
        path.mkdir(parents=True, exist_ok=True)
        self.db_file = path / "embedding-cache.sqlite3"
        self._lock = threading.Lock()
        with sqlite3.connect(self.db_file) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    key TEXT PRIMARY KEY,
                    vector TEXT NOT NULL
                )
                """
            )

    def _key(self, text: str) -> str:
        normalized = " ".join(text.split())
        identity = (
            f"{self.model_name}:{self.normalization_version}:{normalized}"
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def get_many(self, texts: Iterable[str]) -> tuple[list[list[float] | None], list[int]]:
        normalized_texts = list(texts)
        keys = [self._key(text) for text in normalized_texts]
        missing_indexes: list[int] = []
        vectors: list[list[float] | None] = [None] * len(keys)

        with self._lock, sqlite3.connect(self.db_file) as connection:
            for index, key in enumerate(keys):
                row = connection.execute(
                    "SELECT vector FROM embeddings WHERE key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    import json

                    vectors[index] = json.loads(row[0])
                else:
                    missing_indexes.append(index)
        return vectors, missing_indexes

    def put_many(self, texts: Iterable[str], vectors: Iterable[list[float]]) -> None:
        import json

        rows = [
            (self._key(text), json.dumps(vector, separators=(",", ":")))
            for text, vector in zip(texts, vectors)
        ]
        with self._lock, sqlite3.connect(self.db_file) as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                rows,
            )


class CachedEmbeddingProvider:
    def __init__(
        self,
        provider: EmbeddingProvider,
        cache: EmbeddingCache,
        batch_size: int = 64,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.model_name = provider.model_name
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with stage(
            logger,
            "embedding",
            "embedding.embed_documents",
            model=self.model_name,
            requested_count=len(texts),
        ) as embedding_stage:
            if not texts:
                embedding_stage.set(
                    cache_hits=0,
                    cache_misses=0,
                    provider_batches=0,
                )
                return []

            vectors, missing_indexes = self.cache.get_many(texts)
            cache_hits = len(texts) - len(missing_indexes)
            provider_batches = 0
            if missing_indexes:
                for start in range(0, len(missing_indexes), self.batch_size):
                    batch_indexes = missing_indexes[start:start + self.batch_size]
                    batch_texts = [texts[index] for index in batch_indexes]
                    batch_vectors = self.provider.embed_documents(batch_texts)
                    if len(batch_vectors) != len(batch_texts):
                        raise RuntimeError(
                            "Embedding provider returned an unexpected vector count"
                        )
                    self.cache.put_many(batch_texts, batch_vectors)
                    provider_batches += 1
                    for index, vector in zip(batch_indexes, batch_vectors):
                        vectors[index] = vector
            embedding_stage.set(
                cache_hits=cache_hits,
                cache_misses=len(missing_indexes),
                provider_batches=provider_batches,
                returned_count=len(texts),
            )
            return [vector for vector in vectors if vector is not None]

    def embed_query(self, text: str) -> list[float]:
        with stage(
            logger,
            "embedding",
            "embedding.embed_query",
            model=self.model_name,
        ) as query_stage:
            vectors, missing_indexes = self.cache.get_many([text])
            if missing_indexes:
                vector = self.provider.embed_query(text)
                self.cache.put_many([text], [vector])
                query_stage.set(cache_hit=False)
                return vector
            vector = vectors[0]
            if vector is None:
                raise RuntimeError("Embedding cache returned no vector")
            query_stage.set(cache_hit=True)
            return vector
