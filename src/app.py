import asyncio
import hashlib
import io
import logging
import os
import time
import uuid

import pdfplumber
import pymupdf as fitz
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image

from graph import PDFGraph
from pdf_assistant.events import (
    AnswerCompletePayload,
    AnswerDeltaPayload,
    ContextStatusPayload,
    ErrorPayload,
    ImagePreviewPayload,
    IngestionCompletePayload,
    IngestionProgressPayload,
    PagePreviewPayload,
    SourceCitation,
    SourceCitationPayload,
    TablePreviewPayload,
    UIEvent,
)
from pdf_assistant.exceptions import (
    AuthorizationError,
    PDFIngestionError,
    PDFValidationError,
    ProviderError,
)
from pdf_assistant.logging import configure_logging, log_event
from pdf_assistant.ui.streamlit_sink import StreamlitEventSink
from pdf_extractor import PDFExtractor
from rag_pipeline import RAGPipeline

logger = logging.getLogger("pdf_assistant.app")
configure_logging(os.getenv("PDF_ASSISTANT_LOG_LEVEL", "INFO"))
load_dotenv()

st.set_page_config(page_title="PDF AI Agent", layout="wide")
st.title("📄 PDF Assistant")

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
    st.session_state.pil_images = []
    st.session_state.messages = []
    st.session_state.document_id = None
    st.session_state.document_name = None
    st.session_state.ui_assets = {}
    st.session_state.conversation_id = str(uuid.uuid4())
    st.session_state.graph_checkpointer = InMemorySaver()


def emit_event(sink, event_type, payload, document_ids=()):
    event = UIEvent(
        sequence_number=st.session_state.get("ui_sequence", 0),
        event_type=event_type,
        conversation_id=st.session_state.conversation_id,
        document_ids=document_ids,
        payload=payload,
    )
    st.session_state.ui_sequence = event.sequence_number + 1
    asyncio.run(sink.emit(event))


def make_element_id(document_id, document, index):
    identity = (
        f"{document_id}:{document.metadata.get('page', 0)}:"
        f"{document.metadata.get('type', 'text')}:{index}:"
        f"{document.page_content}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def asset_resolver(asset_id):
    return st.session_state.ui_assets.get(asset_id)


def page_resolver(document_id, page):
    try:
        with fitz.open("temp.pdf") as pdf:
            if page < 1 or page > len(pdf):
                return None
            pixmap = pdf[page - 1].get_pixmap(matrix=fitz.Matrix(1.0, 1.0))
            return Image.open(io.BytesIO(pixmap.tobytes("png")))
    except (OSError, ValueError, RuntimeError):
        return None


def table_resolver(document_id, page, table_id):
    try:
        parts = table_id.rsplit(":", 1)
        table_index = int(parts[-1]) if parts else 0
        with pdfplumber.open("temp.pdf") as pdf:
            if page < 1 or page > len(pdf.pages):
                return None
            tables = pdf.pages[page - 1].extract_tables()
            if table_index < 0 or table_index >= len(tables):
                return None
            table = tables[table_index]
            if not table:
                return None
            width = max((len(row) for row in table), default=0)
            normalized = [
                row + [None] * (width - len(row))
                for row in table
            ]
            from pdf_assistant.indexing import table_to_markdown

            return table_to_markdown(normalized)
    except (OSError, ValueError, RuntimeError, IndexError):
        return None

with st.sidebar:
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    if uploaded_file and st.button("Process PDF"):
        with st.status("Analyzing PDF Content...", expanded=True) as status:
            ingestion_started = time.monotonic()
            document_bytes = uploaded_file.getvalue()
            document_id = hashlib.sha256(document_bytes).hexdigest()
            st.session_state.document_id = document_id
            st.session_state.document_name = uploaded_file.name
            st.session_state.ui_sequence = 0
            sink = StreamlitEventSink(
                st,
                progress_container=status,
                asset_resolver=asset_resolver,
            )

            try:
                log_event(
                    logger,
                    "app.process_pdf.started",
                    "ingestion",
                    document_id=document_id,
                    file_name=uploaded_file.name,
                )
                emit_event(
                    sink,
                    "ingestion_progress",
                    IngestionProgressPayload(
                        document_id=document_id,
                        file_name=uploaded_file.name,
                        stage="extracting",
                        completed=0,
                        total=1,
                        status_message="Extracting text, tables, and images...",
                    ),
                    (document_id,),
                )

                with open("temp.pdf", "wb") as f:
                    f.write(document_bytes)

                extractor = PDFExtractor("temp.pdf")
                pipeline = RAGPipeline(extractor)

                emit_event(
                    sink,
                    "ingestion_progress",
                    IngestionProgressPayload(
                        document_id=document_id,
                        file_name=uploaded_file.name,
                        stage="embedding",
                        completed=0,
                        total=1,
                        status_message="Captioning visuals and building the vector index...",
                    ),
                    (document_id,),
                )

                db, images = pipeline.ingest()

                st.session_state.vector_db = db
                st.session_state.pil_images = images
                st.session_state.ui_assets = {}
                for image_index, image_obj in enumerate(images):
                    asset_id = (
                        f"{document_id}:{image_obj['page']}:{image_index}"
                    )
                    st.session_state.ui_assets[asset_id] = image_obj["image"]

                log_event(
                    logger,
                    "app.process_pdf.completed",
                    "ingestion",
                    document_id=document_id,
                    file_name=uploaded_file.name,
                    page_count=extractor.pages_count,
                    image_count=len(images),
                    duration_ms=round(
                        (time.monotonic() - ingestion_started) * 1000,
                        3,
                    ),
                )
                emit_event(
                    sink,
                    "ingestion_complete",
                    IngestionCompletePayload(
                        document_id=document_id,
                        file_name=uploaded_file.name,
                        page_count=extractor.pages_count,
                        text_count=extractor.pages_count,
                        table_count=getattr(pipeline, "table_count", 0),
                        image_count=len(images),
                        ocr_count=0,
                        elapsed_seconds=time.monotonic() - ingestion_started,
                    ),
                    (document_id,),
                )
                status.update(label="RAG Ready!", state="complete")
            except (
                PDFValidationError,
                PDFIngestionError,
                ProviderError,
                AuthorizationError,
                OSError,
                RuntimeError,
                ValueError,
            ):
                logger.exception("PDF ingestion failed")
                log_event(
                    logger,
                    "app.process_pdf.failed",
                    "ingestion",
                    level=logging.ERROR,
                    document_id=document_id,
                    file_name=uploaded_file.name,
                    error_type="ingestion_error",
                )
                emit_event(
                    sink,
                    "error",
                    ErrorPayload(
                        code="ingestion_failed",
                        message=(
                            "The PDF could not be processed. "
                            "Please try another valid PDF."
                        ),
                        retryable=True,
                        retry_action="Upload a different PDF",
                    ),
                    (document_id,),
                )

if st.session_state.vector_db:
    bot = PDFGraph(
        st.session_state.vector_db,
        st.session_state.pil_images,
        tenant_id="default",
        document_ids=(
            (st.session_state.document_id,)
            if st.session_state.document_id
            else ()
        ),
        pdf_path="temp.pdf",
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        checkpointer=st.session_state.graph_checkpointer,
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about the PDF..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            answer_container = st.empty()
            source_container = st.container()
            sink = StreamlitEventSink(
                st,
                answer_container=answer_container,
                source_container=source_container,
                asset_resolver=asset_resolver,
                page_resolver=page_resolver,
                table_resolver=table_resolver,
            )
            document_ids = (
                (st.session_state.document_id,)
                if st.session_state.document_id
                else ()
            )

            try:
                inputs = {"messages": [HumanMessage(content=prompt)]}
                config = {
                    "configurable": {
                        "thread_id": st.session_state.conversation_id
                    }
                }
                answer_started = time.perf_counter()
                log_event(
                    logger,
                    "app.answer.started",
                    "generation",
                    document_ids=document_ids,
                    conversation_id=st.session_state.conversation_id,
                    question_characters=len(prompt),
                )
                final_state = bot.invoke(inputs, config=config)
                response = final_state["messages"][-1].content

                answer_status = final_state.get(
                    "answer_status",
                    "insufficient_context",
                )
                log_event(
                    logger,
                    "app.answer.completed",
                    "generation",
                    document_ids=document_ids,
                    conversation_id=st.session_state.conversation_id,
                    answer_status=answer_status,
                    source_count=len(final_state.get("sources", [])),
                    response_characters=len(str(response)),
                    duration_ms=round(
                        (time.perf_counter() - answer_started) * 1000,
                        3,
                    ),
                )

                for start in range(0, len(response), 80):
                    emit_event(
                        sink,
                        "answer_delta",
                        AnswerDeltaPayload(
                            delta=response[start:start + 80]
                        ),
                        document_ids,
                    )

                context_docs = final_state.get("context_docs", [])
                enough_context = bool(context_docs)
                graph_answer_status = final_state.get(
                    "answer_status",
                    "insufficient_context",
                )
                answer_confidence = (
                    float(
                        final_state.get(
                            "answer_confidence",
                            0.85
                            if graph_answer_status == "answered"
                            else 0.0,
                        )
                    )
                )
                emit_event(
                    sink,
                    "context_status",
                    ContextStatusPayload(
                        document_count=(
                            1 if st.session_state.document_id else 0
                        ),
                        source_count=(
                            min(len(context_docs), 5)
                            if graph_answer_status == "answered"
                            else 0
                        ),
                        insufficient_context=(
                            graph_answer_status != "answered"
                        ),
                        confidence=answer_confidence,
                    ),
                    document_ids,
                )
                emit_event(
                    sink,
                    "answer_complete",
                    AnswerCompletePayload(
                        status=graph_answer_status,
                        confidence=answer_confidence,
                        answer_id=hashlib.sha256(
                            response.encode("utf-8")
                        ).hexdigest(),
                    ),
                    document_ids,
                )

                sources = []
                displayed_context_docs = (
                    context_docs[:5]
                    if graph_answer_status == "answered"
                    else []
                )
                for index, document in enumerate(displayed_context_docs):
                    metadata = document.metadata
                    element_type = metadata.get("type", "text")
                    if element_type not in {"text", "table", "image", "ocr"}:
                        element_type = "text"
                    quote = (
                        document.page_content[:240]
                        if element_type in {"text", "ocr"}
                        else None
                    )
                    sources.append(SourceCitation(
                        document_id=st.session_state.document_id or "unknown",
                        file_name=st.session_state.document_name or "PDF",
                        page=int(metadata.get("page", 1)),
                        element_type=element_type,
                        element_id=make_element_id(
                            st.session_state.document_id or "unknown",
                            document,
                            index,
                        ),
                        quote=quote,
                    ))

                if sources and graph_answer_status == "answered":
                    emit_event(
                        sink,
                        "source_citation",
                        SourceCitationPayload(sources=tuple(sources)),
                        document_ids,
                    )

                cited_pages = sorted({
                    int(document.metadata.get("page", 1))
                    for document in context_docs
                })
                for page in (
                    cited_pages[:5]
                    if graph_answer_status == "answered"
                    else []
                ):
                    emit_event(
                        sink,
                        "page_preview",
                        PagePreviewPayload(
                            document_id=(
                                st.session_state.document_id or "unknown"
                            ),
                            page=page,
                        ),
                        document_ids,
                    )

                for document in (
                    context_docs
                    if graph_answer_status == "answered"
                    else []
                ):
                    metadata = document.metadata
                    if metadata.get("type") == "table":
                        page = int(metadata.get("page", 1))
                        table_index = int(metadata.get("table_index", 0))
                        table_id = (
                            f"{st.session_state.document_id or 'unknown'}:"
                            f"{page}:{table_index}"
                        )
                        emit_event(
                            sink,
                            "table_preview",
                            TablePreviewPayload(
                                document_id=(
                                    st.session_state.document_id or "unknown"
                                ),
                                page=page,
                                table_id=table_id,
                            ),
                            document_ids,
                        )

                relevant_images = final_state.get("relevant_images", [])
                for img_obj in (
                    relevant_images[:3]
                    if graph_answer_status == "answered"
                    else []
                ):
                    asset_id = img_obj.get("asset_id")
                    if asset_id is None:
                        asset_id = (
                            f"{st.session_state.document_id or 'unknown'}:"
                            f"{img_obj['page']}:{img_obj.get('index', 0)}"
                        )
                    if asset_id is not None:
                        emit_event(
                            sink,
                            "image_preview",
                            ImagePreviewPayload(
                                document_id=(
                                    st.session_state.document_id or "unknown"
                                ),
                                page=int(img_obj["page"]),
                                asset_id=asset_id,
                            ),
                            document_ids,
                        )

                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )
            except (
                PDFValidationError,
                PDFIngestionError,
                ProviderError,
                AuthorizationError,
                OSError,
                RuntimeError,
                ValueError,
            ):
                logger.exception("PDF answer generation failed")
                log_event(
                    logger,
                    "app.answer.failed",
                    "generation",
                    level=logging.ERROR,
                    document_ids=document_ids,
                    conversation_id=st.session_state.conversation_id,
                    error_type="answer_generation_error",
                )
                emit_event(
                    sink,
                    "error",
                    ErrorPayload(
                        code="generation_failed",
                        message=(
                            "The answer could not be generated. "
                            "Check the provider configuration and try again."
                        ),
                        retryable=True,
                        retry_action="Retry the question",
                    ),
                    document_ids,
                )
else:
    st.info("Please upload a PDF to begin.")
