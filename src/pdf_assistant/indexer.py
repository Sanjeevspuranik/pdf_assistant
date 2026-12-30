"""Incremental document indexing service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from .indexing import (
    ChunkingConfig,
    DocumentChunker,
    IndexManifest,
    IndexManifestStore,
)
from .logging import stage
from .vectorstores import VectorRepository

logger = logging.getLogger("pdf_assistant.indexer")


@dataclass(frozen=True, slots=True)
class IndexingResult:
    document_id: str
    added_or_updated: int
    deleted: int
    unchanged: int
    total: int


class IncrementalIndexer:
    def __init__(
        self,
        repository: VectorRepository,
        db_path: str | Path,
        embedding_model: str,
        chunking_config: ChunkingConfig | None = None,
        chunking_version: str = "1",
        batch_size: int = 64,
    ) -> None:
        self.repository = repository
        self.manifest_store = IndexManifestStore(db_path)
        self.chunker = DocumentChunker(chunking_config)
        self.embedding_model = embedding_model
        self.chunking_version = chunking_version
        self.batch_size = batch_size

    def index(
        self,
        document_id: str,
        file_name: str,
        tenant_id: str,
        text_documents: list[Document],
        table_documents: list[Document],
        image_documents: list[Document],
    ) -> IndexingResult:
        with stage(
            logger,
            "indexing",
            "indexer.plan_and_apply",
            document_id=document_id,
            tenant_id=tenant_id,
        ) as index_stage:
            desired = self.chunker.chunk(
                document_id,
                file_name,
                tenant_id,
                text_documents,
                table_documents,
                image_documents,
            )
            desired_by_id = {
                document.id: document
                for document in desired
                if document.id
            }
            desired_ids = set(desired_by_id)

            existing_ids = self.repository.get_ids(tenant_id, document_id)
            manifest = self.manifest_store.load(tenant_id, document_id)
            if (
                manifest is not None
                and manifest.embedding_model == self.embedding_model
                and manifest.chunking_version == self.chunking_version
            ):
                existing_ids |= set(manifest.chunk_ids)

            unchanged_ids = existing_ids & desired_ids
            upsert_ids = desired_ids - unchanged_ids
            delete_ids = existing_ids - desired_ids

            upsert_documents = [
                desired_by_id[chunk_id]
                for chunk_id in sorted(upsert_ids)
            ]
            applied_batches = 0
            for start in range(0, len(upsert_documents), self.batch_size):
                batch = upsert_documents[start:start + self.batch_size]
                self.repository.upsert(batch)
                applied_batches += 1
            if delete_ids:
                self.repository.delete(sorted(delete_ids))

            self.manifest_store.save(
                IndexManifest(
                    document_id=document_id,
                    tenant_id=tenant_id,
                    embedding_model=self.embedding_model,
                    chunking_version=self.chunking_version,
                    chunk_ids=tuple(sorted(desired_ids)),
                )
            )
            result = IndexingResult(
                document_id=document_id,
                added_or_updated=len(upsert_ids),
                deleted=len(delete_ids),
                unchanged=len(unchanged_ids),
                total=len(desired_ids),
            )
            index_stage.set(
                added_or_updated=result.added_or_updated,
                deleted=result.deleted,
                unchanged=result.unchanged,
                total=result.total,
                upsert_batches=applied_batches,
            )
            return result
