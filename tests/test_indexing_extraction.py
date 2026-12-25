import tempfile
import unittest
from pathlib import Path

import fitz
from langchain_core.documents import Document

from pdf_assistant.embedding import CachedEmbeddingProvider, EmbeddingCache
from pdf_assistant.ids import asset_id, chunk_id, document_id, element_id
from pdf_assistant.indexer import IncrementalIndexer
from pdf_assistant.indexing import (
    ChunkingConfig,
    DocumentChunker,
    IndexManifest,
    IndexManifestStore,
    table_to_markdown,
)
from pdf_assistant.vectorstores import ChromaVectorRepository
from pdf_extractor import PDFExtractor


class FakeEmbeddingProvider:
    model_name = "fake-model"

    def __init__(self):
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[float(index), 1.0] for index, _ in enumerate(texts)]

    def embed_query(self, text):
        self.query_calls.append(text)
        return [1.0, 1.0]


class FakeVectorRepository:
    def __init__(self):
        self.ids = set()
        self.upserts = []
        self.deleted = []

    def get_ids(self, tenant_id, document_hash):
        return set(self.ids)

    def upsert(self, documents):
        ids = [document.id for document in documents]
        self.ids.update(ids)
        self.upserts.append(ids)
        return ids

    def delete(self, ids):
        ids = list(ids)
        self.ids.difference_update(ids)
        self.deleted.append(ids)


class IndexingExtractionTests(unittest.TestCase):
    def test_document_and_asset_ids_are_deterministic(self):
        data = b"identical pdf bytes"
        first = document_id(data)
        second = document_id(data)

        self.assertEqual(first, second)
        self.assertEqual(asset_id(first, 3, 2), asset_id(first, 3, 2))
        self.assertNotEqual(asset_id(first, 3, 2), asset_id(first, 3, 3))

    def test_element_and_chunk_ids_use_content_and_location(self):
        first = element_id("doc", 4, "text", "Hello world", 0)
        second = element_id("doc", 4, "text", "Hello world", 0)
        changed = element_id("doc", 5, "text", "Hello world", 0)

        self.assertEqual(first, second)
        self.assertNotEqual(first, changed)
        self.assertNotEqual(
            chunk_id(first, 0),
            chunk_id(first, 1),
        )

    def test_table_markdown_preserves_values(self):
        markdown = table_to_markdown([
            ["Item", "Cost"],
            ["Plan A", "100"],
        ])

        self.assertIn("| Item | Cost |", markdown)
        self.assertIn("| Plan A | 100 |", markdown)
        self.assertIn("---", markdown)

    def test_chunker_produces_stable_unique_documents(self):
        chunker = DocumentChunker(
            ChunkingConfig(text_chunk_size=40, text_chunk_overlap=5)
        )
        text = Document(
            page_content="A stable text chunk about PDF indexing.",
            metadata={"page": 2, "type": "text"},
        )

        first = chunker.chunk(
            "doc",
            "manual.pdf",
            "tenant",
            [text],
            [],
            [],
        )
        second = chunker.chunk(
            "doc",
            "manual.pdf",
            "tenant",
            [text],
            [],
            [],
        )

        self.assertTrue(first)
        self.assertEqual(
            [document.id for document in first],
            [document.id for document in second],
        )
        self.assertEqual(first[0].metadata["document_id"], "doc")
        self.assertEqual(first[0].metadata["tenant_id"], "tenant")
        self.assertEqual(first[0].metadata["page"], 2)

    def test_embedding_cache_avoids_duplicate_provider_calls(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            provider = FakeEmbeddingProvider()
            cache = EmbeddingCache(temp_dir, "fake-model")
            cached = CachedEmbeddingProvider(
                provider,
                cache,
                batch_size=2,
            )

            first = cached.embed_documents(["Hello", "World"])
            second = cached.embed_documents(["Hello", "World"])

            self.assertEqual(first, second)
            self.assertEqual(len(provider.document_calls), 1)
            self.assertEqual(provider.document_calls[0], ["Hello", "World"])

    def test_incremental_indexer_skips_unchanged_document(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repository = FakeVectorRepository()
            indexer = IncrementalIndexer(
                repository,
                temp_dir,
                embedding_model="fake-model",
                chunking_config=ChunkingConfig(
                    text_chunk_size=100,
                    text_chunk_overlap=10,
                ),
            )
            text = Document(
                page_content="Unchanged PDF content.",
                metadata={"page": 1, "type": "text"},
            )

            first = indexer.index(
                "doc",
                "manual.pdf",
                "tenant-a",
                [text],
                [],
                [],
            )
            second = indexer.index(
                "doc",
                "manual.pdf",
                "tenant-a",
                [text],
                [],
                [],
            )

            self.assertGreater(first.added_or_updated, 0)
            self.assertEqual(second.added_or_updated, 0)
            self.assertGreater(second.unchanged, 0)
            self.assertEqual(second.deleted, 0)

    def test_index_manifest_isolated_by_tenant(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = IndexManifestStore(temp_dir)
            store.save(
                IndexManifest(
                    document_id="doc",
                    tenant_id="tenant-a",
                    embedding_model="model",
                    chunking_version="1",
                    chunk_ids=("chunk-a",),
                )
            )

            tenant_a = store.load("tenant-a", "doc")
            tenant_b = store.load("tenant-b", "doc")

            self.assertIsNotNone(tenant_a)
            self.assertIsNone(tenant_b)
            self.assertEqual(tenant_a.chunk_ids, ("chunk-a",))

    def test_pdf_extractor_returns_structured_text_elements(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "generated.pdf"
            with fitz.open() as pdf:
                page = pdf.new_page(width=300, height=300)
                page.insert_text((50, 50), "Structured extraction test")
                pdf.save(pdf_path)

            extractor = PDFExtractor(str(pdf_path), workers=2)
            result = extractor.extract_structured("generated-doc")

            self.assertTrue(result.elements)
            text_elements = [
                element
                for element in result.elements
                if element.element_type == "text"
            ]
            self.assertTrue(text_elements)
            self.assertIn(
                "Structured extraction test",
                text_elements[0].content,
            )
            self.assertEqual(result.failures, [])

    def test_chroma_repository_upsert_get_and_delete(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            provider = FakeEmbeddingProvider()
            provider.embed_documents = lambda texts: [
                [float(index), 1.0]
                for index, _ in enumerate(texts)
            ]
            repository = ChromaVectorRepository(
                persist_directory=temp_dir,
                embedding=provider,
                collection_name="indexing-smoke",
            )
            document = Document(
                id="stable-chunk-id",
                page_content="Chroma smoke test content",
                metadata={
                    "tenant_id": "tenant-a",
                    "document_id": "doc-a",
                    "page": 1,
                    "type": "text",
                },
            )

            repository.upsert([document])
            ids = repository.get_ids("tenant-a", "doc-a")

            self.assertIn("stable-chunk-id", ids)

            repository.delete(["stable-chunk-id"])
            ids_after_delete = repository.get_ids("tenant-a", "doc-a")
            self.assertNotIn("stable-chunk-id", ids_after_delete)


if __name__ == "__main__":
    unittest.main()
