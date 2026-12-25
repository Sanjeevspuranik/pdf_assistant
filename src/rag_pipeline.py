import fitz  # PyMuPDF
import torch
from langchain_core.documents import Document
from transformers import BlipForConditionalGeneration, BlipProcessor

from pdf_assistant.embedding import (
    CachedEmbeddingProvider,
    EmbeddingCache,
    HuggingFaceEmbeddingProvider,
)
from pdf_assistant.ids import document_id
from pdf_assistant.indexer import IncrementalIndexer
from pdf_assistant.indexing import table_to_markdown
from pdf_assistant.vectorstores import ChromaVectorRepository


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

    def _generate_captions(self, image_list):
        if self._processor is None:
            self._processor = BlipProcessor.from_pretrained(
                "Salesforce/blip-image-captioning-base")
            self._caption_model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base").to(self.device)
        captioned_docs = []
        for item in image_list:
            inputs = self._processor(
                images=item['image'], return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self._caption_model.generate(**inputs, max_new_tokens=40)
                caption = self._processor.decode(
                    out[0],
                    skip_special_tokens=True,
                )
            captioned_docs.append(Document(
                page_content=f"Visual: {caption}",
                metadata={
                    "page": item['page'],
                    "type": "image",
                    "asset_id": item.get("asset_id"),
                }
            ))
        return captioned_docs

    def ingest(self):
        images, tables = self.extractor.extract_all()
        document_hash = document_id(self.extractor.pdf_path)
        file_name = str(self.extractor.pdf_path)

        text_docs = []
        with fitz.open(self.extractor.pdf_path) as doc:
            for i, page in enumerate(doc):
                text_docs.append(Document(page_content=page.get_text(), metadata={
                                 "page": i+1, "type": "text"}))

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

        image_docs = self._generate_captions(images)
        provider = HuggingFaceEmbeddingProvider(self.embedding_model)
        cache = EmbeddingCache(
            self.db_path,
            self.embedding_model,
        )
        embedding = CachedEmbeddingProvider(provider, cache, batch_size=64)
        repository = ChromaVectorRepository(
            persist_directory=self.db_path,
            embedding=embedding,
        )
        indexer = IncrementalIndexer(
            repository=repository,
            db_path=self.db_path,
            embedding_model=self.embedding_model,
        )
        indexer.index(
            document_id=document_hash,
            file_name=file_name,
            tenant_id=self.tenant_id,
            text_documents=text_docs,
            table_documents=table_docs,
            image_documents=image_docs,
        )
        return repository.open(), images
