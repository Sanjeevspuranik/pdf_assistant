"""Authorized deterministic tools for PDF document access."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PageLookupResult:
    document_id: str
    tenant_id: str
    page: int
    text: str


class PDFDocumentTools:
    def __init__(
        self,
        pdf_path: str | None = None,
        document_id: str | None = None,
        tenant_id: str = "default",
    ) -> None:
        self.pdf_path = pdf_path
        self.document_id = document_id
        self.tenant_id = tenant_id

    def get_page_text(self, tenant_id: str, document_id: str, page: int) -> PageLookupResult:
        if tenant_id != self.tenant_id:
            raise PermissionError("Document tenant mismatch")
        if document_id != self.document_id:
            raise PermissionError("Document scope mismatch")
        if page < 1:
            raise ValueError("Page number must be positive")
        if not self.pdf_path:
            return PageLookupResult(
                document_id=document_id,
                tenant_id=tenant_id,
                page=page,
                text="",
            )

        import pymupdf as fitz

        with fitz.open(self.pdf_path) as pdf:
            if page > len(pdf):
                raise ValueError("Page number exceeds document length")
            text = pdf[page - 1].get_text()
        return PageLookupResult(
            document_id=document_id,
            tenant_id=tenant_id,
            page=page,
            text=text,
        )
