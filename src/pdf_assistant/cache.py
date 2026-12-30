"""Disk-backed caches for PDF extraction and BLIP image captions."""

from __future__ import annotations

import io
import json
import sqlite3
import threading
from pathlib import Path

from langchain_core.documents import Document
from PIL import Image


class DocumentCache:
    EXTRACTION_VERSION = "1"

    def __init__(self, db_path: str | Path) -> None:
        self.cache_dir = Path(db_path) / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_file = self.cache_dir / "document-cache.sqlite3"
        self._lock = threading.Lock()
        with sqlite3.connect(self.db_file) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS extraction_cache (
                    document_id TEXT PRIMARY KEY,
                    extraction_version TEXT NOT NULL,
                    text_documents_json TEXT NOT NULL,
                    table_documents_json TEXT NOT NULL,
                    images_json TEXT NOT NULL,
                    image_blobs_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS caption_cache (
                    image_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    caption TEXT NOT NULL
                )
                """
            )

    def load_extraction(
        self,
        document_id: str,
    ) -> tuple[list[Document], list[Document], list[dict]] | None:
        with self._lock, sqlite3.connect(self.db_file) as connection:
            row = connection.execute(
                """
                SELECT text_documents_json,
                       table_documents_json,
                       images_json,
                       image_blobs_json
                FROM extraction_cache
                WHERE document_id = ? AND extraction_version = ?
                """,
                (document_id, self.EXTRACTION_VERSION),
            ).fetchone()
        if row is None:
            return None

        text_documents = [
            Document(
                id=item.get("id"),
                page_content=item["page_content"],
                metadata=item["metadata"],
            )
            for item in json.loads(row[0])
        ]
        table_documents = [
            Document(
                id=item.get("id"),
                page_content=item["page_content"],
                metadata=item["metadata"],
            )
            for item in json.loads(row[1])
        ]
        image_records = json.loads(row[2])
        image_blobs = json.loads(row[3])

        images = []
        for record, blob_b64 in zip(image_records, image_blobs):
            import base64

            pil_image = Image.open(
                io.BytesIO(base64.b64decode(blob_b64))
            ).copy()
            images.append({
                "page": record["page"],
                "index": record["index"],
                "asset_id": record.get("asset_id"),
                "image": pil_image,
            })
        return text_documents, table_documents, images

    def save_extraction(
        self,
        document_id: str,
        text_documents: list[Document],
        table_documents: list[Document],
        images: list[dict],
    ) -> None:
        def serialize_documents(documents: list[Document]) -> str:
            return json.dumps(
                [
                    {
                        "id": document.id,
                        "page_content": document.page_content,
                        "metadata": document.metadata,
                    }
                    for document in documents
                ],
                ensure_ascii=False,
                sort_keys=True,
            )

        image_records = []
        image_blobs = []
        import base64

        for item in images:
            pil_image = item["image"]
            buffer = io.BytesIO()
            pil_image.save(buffer, format="PNG")
            image_records.append({
                "page": item["page"],
                "index": item["index"],
                "asset_id": item.get("asset_id"),
            })
            image_blobs.append(
                base64.b64encode(buffer.getvalue()).decode("ascii")
            )

        with self._lock, sqlite3.connect(self.db_file) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO extraction_cache (
                    document_id,
                    extraction_version,
                    text_documents_json,
                    table_documents_json,
                    images_json,
                    image_blobs_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    self.EXTRACTION_VERSION,
                    serialize_documents(text_documents),
                    serialize_documents(table_documents),
                    json.dumps(
                        image_records,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    json.dumps(
                        image_blobs,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                ),
            )

    def load_caption(
        self,
        image_key: str,
        model_name: str,
    ) -> str | None:
        with self._lock, sqlite3.connect(self.db_file) as connection:
            row = connection.execute(
                """
                SELECT caption
                FROM caption_cache
                WHERE image_key = ? AND model_name = ?
                """,
                (image_key, model_name),
            ).fetchone()
        return row[0] if row else None

    def save_caption(
        self,
        image_key: str,
        model_name: str,
        caption: str,
    ) -> None:
        with self._lock, sqlite3.connect(self.db_file) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO caption_cache (
                    image_key,
                    model_name,
                    caption
                ) VALUES (?, ?, ?)
                """,
                (image_key, model_name, caption),
            )
