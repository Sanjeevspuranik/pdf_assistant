"""Extraction contracts and structured results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from PIL import Image

ElementType = Literal["text", "table", "image", "ocr"]


@dataclass(frozen=True, slots=True)
class ExtractedElement:
    document_id: str
    page: int
    element_type: ElementType
    ordinal: int
    content: str | None = None
    image: Image.Image | None = None
    bbox: tuple[float, float, float, float] | None = None
    asset_id: str | None = None
    section: str | None = None


@dataclass(frozen=True, slots=True)
class ExtractionWarning:
    page: int
    stage: str
    message: str


@dataclass(frozen=True, slots=True)
class ExtractionFailure:
    page: int
    stage: str
    exception_type: str
    message: str


@dataclass(slots=True)
class ExtractionBatchResult:
    elements: list[ExtractedElement] = field(default_factory=list)
    warnings: list[ExtractionWarning] = field(default_factory=list)
    failures: list[ExtractionFailure] = field(default_factory=list)


class PageTextExtractor(Protocol):
    def extract(self, pdf_path: str, page_index: int) -> str:
        ...


class PageTableExtractor(Protocol):
    def extract(self, pdf_path: str, page_index: int) -> list[list[str | None]]:
        ...


class PageImageExtractor(Protocol):
    def extract(
        self,
        pdf_path: str,
        page_index: int,
    ) -> list[Image.Image]:
        ...


class PageOCRExtractor(Protocol):
    def extract(self, pdf_path: str, page_index: int) -> str:
        ...
