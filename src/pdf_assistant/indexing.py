"""Document chunking and incremental indexing contracts."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .ids import chunk_id, element_id, hash_bytes


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    text_chunk_size: int = 1000
    text_chunk_overlap: int = 100


def table_to_markdown(table: Iterable[Iterable[str | None]]) -> str:
    rows = [[cell if cell is not None else "" for cell in row] for row in table]
    if not rows:
        return ""
    width = max((len(row) for row in rows), default=0)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    if not normalized:
        return ""
    header = normalized[0]
    separator = ["---"] * width
    output = ["| " + " | ".join(header) + " |"]
    output.append("| " + " | ".join(separator) + " |")
    output.extend("| " + " | ".join(row) + " |" for row in normalized[1:])
    return "\n".join(output)


class DocumentChunker:
    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.text_chunk_size,
            chunk_overlap=self.config.text_chunk_overlap,
        )

    def chunk(
        self,
        document_hash: str,
        file_name: str,
        tenant_id: str,
        text_documents: Iterable[Document],
        table_documents: Iterable[Document],
        image_documents: Iterable[Document],
    ) -> list[Document]:
        chunks: list[Document] = []

        for ordinal, source in enumerate(text_documents):
            for chunk_index, chunk in enumerate(
                self.splitter.split_documents([source])
            ):
                source_type = chunk.metadata.get("type", "text")
                page = int(chunk.metadata.get("page", 1))
                element_hash = element_id(
                    document_hash,
                    page,
                    source_type,
                    chunk.page_content,
                    ordinal,
                )
                chunks.append(
                    Document(
                        id=chunk_id(element_hash, chunk_index),
                        page_content=chunk.page_content,
                        metadata={
                            "tenant_id": tenant_id,
                            "document_id": document_hash,
                            "file_name": file_name,
                            "page": page,
                            "type": source_type,
                            "element_id": element_hash,
                            "chunk_index": chunk_index,
                            "parent_id": f"{document_hash}:page:{page}",
                        }
                        | {
                            key: value
                            for key, value in chunk.metadata.items()
                            if key not in {
                                "tenant_id",
                                "document_id",
                                "file_name",
                                "page",
                                "type",
                            }
                        },
                    )
                )

        for ordinal, source in enumerate(
            list(table_documents) + list(image_documents)
        ):
            page = int(source.metadata.get("page", 1))
            source_type = str(source.metadata.get("type", "text"))
            element_hash = element_id(
                document_hash,
                page,
                source_type,
                source.page_content,
                ordinal,
            )
            chunks.append(
                Document(
                    id=chunk_id(element_hash, 0),
                    page_content=source.page_content,
                    metadata={
                        "tenant_id": tenant_id,
                        "document_id": document_hash,
                        "file_name": file_name,
                        "page": page,
                        "type": source_type,
                        "element_id": element_hash,
                        "chunk_index": 0,
                        "parent_id": f"{document_hash}:page:{page}",
                    }
                    | {
                        key: value
                        for key, value in source.metadata.items()
                        if key not in {
                            "tenant_id",
                            "document_id",
                            "file_name",
                            "page",
                            "type",
                        }
                    },
                )
            )

        unique: dict[str, Document] = {}
        for chunk in chunks:
            if chunk.page_content.strip():
                unique[chunk.id] = chunk
        return list(unique.values())


@dataclass(frozen=True, slots=True)
class IndexManifest:
    document_id: str
    tenant_id: str
    embedding_model: str
    chunking_version: str
    chunk_ids: tuple[str, ...]


class IndexManifestStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)

    def _manifest_path(self, tenant_id: str, document_id: str) -> Path:
        tenant_hash = hash_bytes(f"{tenant_id}".encode())
        return self.db_path / f"{tenant_hash}-{document_id}.manifest.json"

    def load(self, tenant_id: str, document_id: str) -> IndexManifest | None:
        path = self._manifest_path(tenant_id, document_id)
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return IndexManifest(
            document_id=data["document_id"],
            tenant_id=data["tenant_id"],
            embedding_model=data["embedding_model"],
            chunking_version=data["chunking_version"],
            chunk_ids=tuple(data["chunk_ids"]),
        )

    def save(self, manifest: IndexManifest) -> None:
        path = self._manifest_path(
            manifest.tenant_id,
            manifest.document_id,
        )
        path.write_text(
            json.dumps(
                {
                    "document_id": manifest.document_id,
                    "tenant_id": manifest.tenant_id,
                    "embedding_model": manifest.embedding_model,
                    "chunking_version": manifest.chunking_version,
                    "chunk_ids": list(manifest.chunk_ids),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
