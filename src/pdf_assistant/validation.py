"""PDF validation helpers used before extraction or indexing."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from .exceptions import PDFValidationError


def validate_pdf(
    pdf_path: str | Path,
    *,
    max_bytes: int,
    max_pages: int,
) -> tuple[bytes, int]:
    path = Path(pdf_path)
    if not path.is_file():
        raise PDFValidationError(f"PDF file does not exist: {path.name}")

    data = path.read_bytes()
    if not data.startswith(b"%PDF"):
        raise PDFValidationError(f"File is not a valid PDF: {path.name}")
    if len(data) > max_bytes:
        raise PDFValidationError(
            f"PDF exceeds the {max_bytes // (1024 * 1024)} MB size limit"
        )

    try:
        with fitz.open(stream=data, filetype="pdf") as document:
            page_count = len(document)
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise PDFValidationError(
            f"PDF could not be opened: {path.name}"
        ) from exc

    if page_count < 1:
        raise PDFValidationError(f"PDF has no readable pages: {path.name}")
    if page_count > max_pages:
        raise PDFValidationError(
            f"PDF exceeds the {max_pages}-page limit"
        )
    return data, page_count
