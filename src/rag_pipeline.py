import hashlib
import io
import logging

import pymupdf as fitz
import torch
from langchain_core.documents import Document
from transformers import BlipForConditionalGeneration, BlipProcessor

from pdf_assistant.cache import DocumentCache
from pdf_assistant.embedding import (
    CachedEmbeddingProvider,
    EmbeddingCache,
    HuggingFaceEmbeddingProvider,
)
from pdf_assistant.ids import document_id
from pdf_assistant.indexer import IncrementalIndexer
from pdf_assistant.indexing import table_to_markdown
from pdf_assistant.logging import stage
from pdf_assistant.vectorstores import ChromaVectorRepository

logger = logging.getLogger("pdf_assistant.rag")


class RAGPipeline:
    def __init__(
        self,
        extractor,
        db_path="./chroma_db",
        tenant_id="default",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.extractor = extractor
        self.db_path = db_path
        self.tenant_id = tenant_id
        self.embedding_model = embedding_model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = None
        self._caption_model = None
        self._embedding_provider = None
        self.caption_model_name = "Salesforce/blip-image-captioning-base"
        self.document_cache = DocumentCache(db_path)

    @staticmethod
    def _image_key(image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    def _generate_captions(self, image_list):
        with stage(
            logger,
            "captioning",
            "rag.generate_image_captions",
            image_count=len(image_list),
            device=self.device,
        ) as caption_stage:
            captioned_docs = []
            cache_hits = 0
            uncached_images = []
            for item in image_list:
                image_key = self._image_key(item["image"])
                cached_caption = self.document_cache.load_caption(
                    image_key,
                    self.caption_model_name,
                )
                if cached_caption is not None:
                    cache_hits += 1
                    caption = cached_caption
                else:
                    uncached_images.append((item, image_key))
                    continue
                captioned_docs.append(Document(
                    page_content=f"Visual: {caption}",
                    metadata={
                        "page": item['page'],
                        "type": "image",
                        "asset_id": item.get("asset_id"),
                    }
                ))

            if uncached_images and self._processor is None:
                self._processor = BlipProcessor.from_pretrained(
                    self.caption_model_name
                )
                self._caption_model = BlipForConditionalGeneration.from_pretrained(
                    self.caption_model_name
                ).to(self.device)

            for item, image_key in uncached_images:
                inputs = self._processor(
                    images=item['image'], return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out = self._caption_model.generate(**inputs, max_new_tokens=40)
                    caption = self._processor.decode(
                        out[0],
                        skip_special_tokens=True,
                    )
                self.document_cache.save_caption(
                    image_key,
                    self.caption_model_name,
                    caption,
                )
                captioned_docs.append(Document(
                    page_content=f"Visual: {caption}",
                    metadata={
                        "page": item['page'],
                        "type": "image",
                        "asset_id": item.get("asset_id"),
                    }
                ))
            caption_stage.set(
                captioned_images=len(captioned_docs),
                cache_hits=cache_hits,
                generated_captions=len(uncached_images),
            )
            return captioned_docs

    def ingest(self):
        with stage(
            logger,
            "ingestion",
            "rag.ingest",
            tenant_id=self.tenant_id,
        ) as ingest_stage:
            document_hash = document_id(self.extractor.pdf_path)
            file_name = str(self.extractor.pdf_path)
            ingest_stage.set(document_id=document_hash)

            cached = self.document_cache.load_extraction(document_hash)
            if cached is not None:
                text_docs, table_docs, images = cached
                self.table_count = len(table_docs)
                ingest_stage.set(
                    extraction_cache_hit=True,
                    text_documents=len(text_docs),
                    table_documents=len(table_docs),
                    image_documents=len(images),
                )
            else:
                ingest_stage.set(extraction_cache_hit=False)
                images, tables = self.extractor.extract_all()

                with stage(
                    logger,
                    "text_documents",
                    "rag.build_text_documents",
                ) as text_stage:
                    text_docs = []
                    with fitz.open(self.extractor.pdf_path) as doc:
                        for i, page in enumerate(doc):
                            text_docs.append(Document(
                                page_content=page.get_text(),
                                metadata={"page": i + 1, "type": "text"},
                            ))
                    text_stage.set(
                        document_count=len(text_docs),
                        page_count=len(text_docs),
                    )

                with stage(
                    logger,
                    "table_documents",
                    "rag.build_table_documents",
                ) as table_stage:
                    table_docs = [
                        Document(
                            page_content=f"Table:\n{table_to_markdown(table)}",
                            metadata={
                                "page": page_entry['page'],
                                "type": "table",
                                "table_index": table_index,
                            },
                        )
                        for page_entry in tables
                        for table_index, table in enumerate(page_entry['tables'])
                        if table
                    ]
                    self.table_count = len(table_docs)
                    table_stage.set(document_count=len(table_docs))

                self.document_cache.save_extraction(
                    document_hash,
                    text_docs,
                    table_docs,
                    images,
                )

            image_docs = self._generate_captions(images)

            with stage(
                logger,
                "embedding",
                "rag.initialize_embedding",
                model=self.embedding_model,
            ):
                if self._embedding_provider is None:
                    provider = HuggingFaceEmbeddingProvider(
                        self.embedding_model
                    )
                    self._embedding_provider = provider
                else:
                    provider = self._embedding_provider
                cache = EmbeddingCache(
                    self.db_path,
                    self.embedding_model,
                )
                embedding = CachedEmbeddingProvider(
                    provider,
                    cache,
                    batch_size=64,
                )

            with stage(
                logger,
                "indexing",
                "rag.incremental_index",
                document_id=document_hash,
                tenant_id=self.tenant_id,
            ) as index_stage:
                repository = ChromaVectorRepository(
                    persist_directory=self.db_path,
                    embedding=embedding,
                )
                indexer = IncrementalIndexer(
                    repository=repository,
                    db_path=self.db_path,
                    embedding_model=self.embedding_model,
                )
                result = indexer.index(
                    document_id=document_hash,
                    file_name=file_name,
                    tenant_id=self.tenant_id,
                    text_documents=text_docs,
                    table_documents=table_docs,
                    image_documents=image_docs,
                )
                index_stage.set(
                    added_or_updated=result.added_or_updated,
                    deleted=result.deleted,
                    unchanged=result.unchanged,
                    total=result.total,
                )
            ingest_stage.set(
                text_documents=len(text_docs),
                table_documents=len(table_docs),
                image_documents=len(image_docs),
            )
            return repository.open(), images
