"""Public synchronous and streaming API for PDF Assistant."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import tempfile
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict, Field

from .compat import PDFAssistantGraph
from .config import PDFAssistantConfig
from .events import (
    AnswerCompletePayload,
    AnswerDeltaPayload,
    ContextStatusPayload,
    PagePreviewPayload,
    SourceCitation,
    SourceCitationPayload,
    UIEvent,
)
from .exceptions import PDFIngestionError, ProviderError
from .retrieval import RetrievalConfig


class AnswerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    status: str
    confidence: float = Field(ge=0.0, le=1.0)
    answer_id: str
    sources: tuple[SourceCitation, ...] = ()
    relevant_pages: tuple[int, ...] = ()


class IndexResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    file_name: str
    page_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    table_count: int = Field(ge=0)


class PDFAssistant:
    """Reusable API for indexing and querying one PDF document."""

    def __init__(
        self,
        pdf_path: str | Path,
        config: PDFAssistantConfig | None = None,
        tenant_id: str = "default",
        conversation_id: str | None = None,
    ) -> None:
        self.source_path = Path(pdf_path)
        self.config = config or PDFAssistantConfig.from_env()
        self.tenant_id = tenant_id
        self.conversation_id = conversation_id or str(uuid.uuid4())
        self.document_id = ""
        self.file_name = self.source_path.name
        self.vector_db = None
        self.images: list[dict] = []
        self.graph: PDFAssistantGraph | None = None
        self.checkpointer = InMemorySaver()
        self.cancelled = False
        self._temporary = tempfile.TemporaryDirectory(
            prefix="pdf-assistant-",
        )
        self._working_pdf = Path(self._temporary.name) / "document.pdf"
        self.closed = False

    @classmethod
    def open(
        cls,
        pdf_path: str | Path,
        config: PDFAssistantConfig | None = None,
        tenant_id: str = "default",
        conversation_id: str | None = None,
    ) -> PDFAssistant:
        assistant = cls(
            pdf_path,
            config=config,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
        )
        assistant.index()
        return assistant

    def index(self) -> IndexResult:
        if self.closed:
            raise PDFIngestionError("The PDF Assistant instance is closed")
        if not self.source_path.is_file():
            raise PDFIngestionError(
                f"PDF file does not exist: {self.source_path}"
            )

        max_bytes = self.config.max_pdf_mb * 1024 * 1024
        from pdf_extractor import PDFExtractor
        from rag_pipeline import RAGPipeline

        from .validation import validate_pdf

        pdf_bytes, _ = validate_pdf(
            self.source_path,
            max_bytes=max_bytes,
            max_pages=self.config.max_pages,
        )

        shutil.copyfile(self.source_path, self._working_pdf)
        self.document_id = hashlib.sha256(pdf_bytes).hexdigest()

        extractor = PDFExtractor(
            str(self._working_pdf),
            workers=self.config.workers,
        )
        pipeline = RAGPipeline(
            extractor,
            db_path=str(self.config.chroma_path),
            tenant_id=self.tenant_id,
            embedding_model=self.config.embedding_model,
        )
        self.vector_db, self.images = pipeline.ingest()

        api_key = self.config.get_api_key()
        if not api_key:
            api_key = None

        self.graph = PDFAssistantGraph(
            self.vector_db,
            self.images,
            tenant_id=self.tenant_id,
            document_ids=(self.document_id,),
            pdf_path=str(self._working_pdf),
            model=self.config.openai_model,
            api_key=api_key,
            checkpointer=self.checkpointer,
            retrieval_config=RetrievalConfig(
                k=self.config.retrieval_k,
                candidate_k=self.config.retrieval_candidate_k,
                use_mmr=self.config.retrieval_use_mmr,
                mmr_lambda=self.config.retrieval_mmr_lambda,
                confidence_threshold=(
                    self.config.retrieval_confidence_threshold
                ),
            ),
            provider_timeout=self.config.provider_timeout_seconds,
            provider_retries=self.config.provider_retries,
        )

        return IndexResult(
            document_id=self.document_id,
            file_name=self.file_name,
            page_count=extractor.pages_count,
            image_count=len(self.images),
            table_count=getattr(pipeline, "table_count", 0),
        )

    def cancel(self) -> None:
        self.cancelled = True

    def ask(self, question: str) -> AnswerResult:
        if self.closed:
            raise PDFIngestionError("The PDF Assistant instance is closed")
        if self.cancelled:
            raise asyncio.CancelledError
        if not question.strip():
            return AnswerResult(
                text="Please ask a specific question about the PDF.",
                status="clarification_needed",
                confidence=0.0,
                answer_id=hashlib.sha256(
                    b"clarification"
                ).hexdigest(),
                sources=(),
                relevant_pages=(),
            )
        if self.graph is None:
            raise PDFIngestionError("The PDF has not been indexed")
        if self.config.get_api_key() is None:
            raise ProviderError(
                "OPENAI_API_KEY is not configured"
            )

        final_state = self.graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"configurable": {"thread_id": self.conversation_id}},
        )
        response = str(final_state["messages"][-1].content)
        status = final_state.get("answer_status", "insufficient_context")
        if status not in {"answered", "insufficient_context", "clarification_needed"}:
            status = "insufficient_context"

        sources: list[SourceCitation] = []
        for source in final_state.get("sources", [])[:5]:
            element_type = source.get("element_type", "text")
            if element_type not in {"text", "table", "image", "ocr"}:
                element_type = "text"
            sources.append(
                SourceCitation(
                    document_id=self.document_id,
                    file_name=self.file_name,
                    page=int(source.get("page", 1)),
                    element_type=element_type,
                    element_id=str(source.get("element_id", "")),
                    quote=source.get("quote"),
                    asset_id=source.get("asset_id"),
                    section=source.get("section"),
                    bbox=source.get("bbox"),
                )
            )

        relevant_pages = tuple(
            sorted({
                int(image["page"])
                for image in final_state.get("relevant_images", [])
                if "page" in image
            })
        )
        confidence = float(
            final_state.get(
                "answer_confidence",
                0.85 if status == "answered" and sources else 0.0,
            )
        )
        answer_id = hashlib.sha256(response.encode("utf-8")).hexdigest()

        return AnswerResult(
            text=response,
            status=status,
            confidence=confidence,
            answer_id=answer_id,
            sources=tuple(sources),
            relevant_pages=relevant_pages,
        )

    async def aask(self, question: str) -> AnswerResult:
        if self.closed:
            raise PDFIngestionError("The PDF Assistant instance is closed")
        if self.cancelled:
            raise asyncio.CancelledError
        return await asyncio.to_thread(self.ask, question)

    async def astream_events(
        self,
        question: str,
        chunk_size: int = 80,
    ) -> AsyncIterator[UIEvent]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        result = await self.aask(question)
        sequence = 0

        for start in range(0, len(result.text), chunk_size):
            if self.cancelled:
                raise asyncio.CancelledError
            chunk = result.text[start:start + chunk_size]
            yield UIEvent(
                sequence_number=sequence,
                event_type="answer_delta",
                conversation_id=self.conversation_id,
                document_ids=(self.document_id,),
                payload=AnswerDeltaPayload(delta=chunk),
            )
            sequence += 1
            await asyncio.sleep(0)

        yield UIEvent(
            sequence_number=sequence,
            event_type="answer_complete",
            conversation_id=self.conversation_id,
            document_ids=(self.document_id,),
            payload=AnswerCompletePayload(
                status=result.status,
                confidence=result.confidence,
                answer_id=result.answer_id,
            ),
        )
        sequence += 1

        if result.sources:
            yield UIEvent(
                sequence_number=sequence,
                event_type="source_citation",
                conversation_id=self.conversation_id,
                document_ids=(self.document_id,),
                payload=SourceCitationPayload(sources=result.sources),
            )
            sequence += 1

        yield UIEvent(
            sequence_number=sequence,
            event_type="context_status",
            conversation_id=self.conversation_id,
            document_ids=(self.document_id,),
            payload=ContextStatusPayload(
                document_count=1,
                source_count=len(result.sources),
                insufficient_context=result.status != "answered",
                confidence=result.confidence,
            ),
        )
        sequence += 1

        for page in result.relevant_pages:
            yield UIEvent(
                sequence_number=sequence,
                event_type="page_preview",
                conversation_id=self.conversation_id,
                document_ids=(self.document_id,),
                payload=PagePreviewPayload(
                    document_id=self.document_id,
                    page=page,
                ),
            )
            sequence += 1

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.cancelled = True
            self._temporary.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
