"""Chroma repository adapter for batched, incremental document vectors."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Protocol

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .embedding import EmbeddingProvider
from .logging import stage

logger = logging.getLogger("pdf_assistant.vectorstore")


class VectorRepository(Protocol):
    def open(self) -> object:
        ...

    def get_ids(self, tenant_id: str, document_id: str) -> set[str]:
        ...

    def upsert(self, documents: list[Document]) -> list[str]:
        ...

    def delete(self, ids: Iterable[str]) -> None:
        ...


class ChromaVectorRepository:
    def __init__(
        self,
        persist_directory: str,
        embedding: EmbeddingProvider,
        collection_name: str = "pdf-assistant",
    ) -> None:
        self.persist_directory = persist_directory
        self.embedding = embedding
        self.collection_name = collection_name
        self._store: Chroma | None = None

    def open(self) -> Chroma:
        if self._store is None:
            with stage(
                logger,
                "vectorstore",
                "chroma.open",
                collection_name=self.collection_name,
            ):
                self._store = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embedding,
                    persist_directory=self.persist_directory,
                )
        return self._store

    def get_ids(self, tenant_id: str, document_id: str) -> set[str]:
        with stage(
            logger,
            "vectorstore",
            "chroma.get_ids",
            tenant_id=tenant_id,
            document_id=document_id,
        ) as get_stage:
            store = self.open()
            result = store.get(
                where={
                    "$and": [
                        {"tenant_id": tenant_id},
                        {"document_id": document_id},
                    ]
                },
                include=[],
            )
            ids = set(result.get("ids", []))
            get_stage.set(existing_count=len(ids))
            return ids

    def upsert(self, documents: list[Document]) -> list[str]:
        if not documents:
            return []
        with stage(
            logger,
            "vectorstore",
            "chroma.upsert",
            document_count=len(documents),
        ) as upsert_stage:
            store = self.open()
            ids = [document.id for document in documents if document.id]
            texts = [document.page_content for document in documents]
            metadatas = [document.metadata for document in documents]

            if len(ids) != len(documents):
                raise RuntimeError("Every indexed document must have a stable ID")

            collection = getattr(store, "_collection", None)
            embeddings = self.embedding.embed_documents(texts)
            if collection is not None:
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    documents=texts,
                )
            else:
                store.delete(ids=ids)
                store.add_texts(
                    texts=texts,
                    metadatas=metadatas,
                    ids=ids,
                )
            upsert_stage.set(upserted_count=len(ids))
            return ids

    def delete(self, ids: Iterable[str]) -> None:
        id_list = list(ids)
        if id_list:
            with stage(
                logger,
                "vectorstore",
                "chroma.delete",
                deleted_count=len(id_list),
            ):
                self.open().delete(ids=id_list)
