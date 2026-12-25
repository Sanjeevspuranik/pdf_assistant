"""Typed, project-specific events emitted by the PDF Assistant package."""

from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerDeltaPayload(EventPayload):
    kind: Literal["answer_delta"] = "answer_delta"
    delta: str


class AnswerCompletePayload(EventPayload):
    kind: Literal["answer_complete"] = "answer_complete"
    status: Literal["answered", "insufficient_context", "clarification_needed"]
    confidence: float = Field(ge=0.0, le=1.0)
    answer_id: str


class SourceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    file_name: str
    page: int = Field(ge=1)
    element_type: Literal["text", "table", "image", "ocr"]
    element_id: str
    quote: str | None = None
    asset_id: str | None = None
    section: str | None = None
    bbox: tuple[float, float, float, float] | None = None


class SourceCitationPayload(EventPayload):
    kind: Literal["source_citation"] = "source_citation"
    sources: tuple[SourceCitation, ...]
    selected_source_id: str | None = None


class PagePreviewPayload(EventPayload):
    kind: Literal["page_preview"] = "page_preview"
    document_id: str
    page: int = Field(ge=1)
    highlight: tuple[float, float, float, float] | None = None


class TablePreviewPayload(EventPayload):
    kind: Literal["table_preview"] = "table_preview"
    document_id: str
    page: int = Field(ge=1)
    table_id: str
    title: str | None = None


class ImagePreviewPayload(EventPayload):
    kind: Literal["image_preview"] = "image_preview"
    document_id: str
    page: int = Field(ge=1)
    asset_id: str
    caption: str | None = None


class ContextStatusPayload(EventPayload):
    kind: Literal["context_status"] = "context_status"
    document_count: int = Field(ge=0)
    source_count: int = Field(ge=0)
    insufficient_context: bool
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ClarificationRequiredPayload(EventPayload):
    kind: Literal["clarification_required"] = "clarification_required"
    question: str
    suggested_actions: tuple[str, ...] = ()


class IngestionProgressPayload(EventPayload):
    kind: Literal["ingestion_progress"] = "ingestion_progress"
    document_id: str | None = None
    file_name: str
    stage: Literal[
        "validating",
        "extracting",
        "captioning",
        "chunking",
        "embedding",
        "indexing",
    ]
    completed: int = Field(ge=0)
    total: int = Field(ge=0)
    status_message: str | None = None


class IngestionCompletePayload(EventPayload):
    kind: Literal["ingestion_complete"] = "ingestion_complete"
    document_id: str
    file_name: str
    page_count: int = Field(ge=0)
    text_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    ocr_count: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0.0)


class ErrorPayload(EventPayload):
    kind: Literal["error"] = "error"
    code: Literal[
        "invalid_pdf",
        "pdf_too_large",
        "page_limit",
        "provider_unavailable",
        "missing_api_key",
        "ingestion_failed",
        "retrieval_failed",
        "generation_failed",
        "unauthorized_document",
        "unexpected",
    ]
    message: str
    retryable: bool
    retry_action: str | None = None


UIEventPayload = Annotated[
    AnswerDeltaPayload | AnswerCompletePayload | SourceCitationPayload | PagePreviewPayload | TablePreviewPayload | ImagePreviewPayload | ContextStatusPayload | ClarificationRequiredPayload | IngestionProgressPayload | IngestionCompletePayload | ErrorPayload,
    Field(discriminator="kind"),
]


class UIEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    sequence_number: int = Field(default=0, ge=0)
    event_type: Literal[
        "answer_delta",
        "answer_complete",
        "source_citation",
        "page_preview",
        "table_preview",
        "image_preview",
        "context_status",
        "clarification_required",
        "ingestion_progress",
        "ingestion_complete",
        "error",
    ]
    conversation_id: str
    document_ids: tuple[str, ...] = ()
    payload: UIEventPayload

    @model_validator(mode="after")
    def validate_event_type_matches_payload(self):
        if self.event_type != self.payload.kind:
            raise ValueError(
                f"event_type '{self.event_type}' does not match "
                f"payload kind '{self.payload.kind}'"
            )
        return self
