import io
import logging
from concurrent.futures import ThreadPoolExecutor

import pdfplumber
import pymupdf as fitz
from PIL import Image

from pdf_assistant.extraction import (
    ExtractedElement,
    ExtractionBatchResult,
    ExtractionFailure,
    ExtractionWarning,
)
from pdf_assistant.ids import asset_id
from pdf_assistant.logging import stage

logger = logging.getLogger("pdf_assistant.extractor")


class PDFExtractor:
    def __init__(self, pdf_path, workers=4):
        self.pdf_path = pdf_path
        self.workers = max(1, int(workers))
        with fitz.open(self.pdf_path) as doc:
            self.pages_count = len(doc)

    def _process_page_images(self, page_index):
        extracted_images = []
        with fitz.open(self.pdf_path) as doc:
            page = doc[page_index]
            for img_idx, img in enumerate(page.get_images(full=True)):
                try:
                    pix = fitz.Pixmap(doc, img[0])
                    if pix.colorspace.n > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pil_img = Image.open(io.BytesIO(pix.tobytes("png")))
                    if pil_img.size[0] > 100 and pil_img.size[1] > 100:
                        extracted_images.append({
                            "page": page_index + 1,
                            "index": img_idx,
                            "image": pil_img
                        })
                    pix = None
                except (ValueError, RuntimeError, OSError) as exc:
                    extracted_images.append({
                        "page": page_index + 1,
                        "index": img_idx,
                        "error": exc,
                    })
        return extracted_images

    def _process_page_tables(self, page_index):
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                page = pdf.pages[page_index]
                return {"page": page_index + 1, "tables": page.extract_tables()}
        except (ValueError, RuntimeError, OSError) as exc:
            return {
                "page": page_index + 1,
                "tables": [],
                "error": exc,
            }

    def extract_all(self):
        with stage(
            logger,
            "extraction",
            "pdf.extract_all",
            page_count=self.pages_count,
            workers=self.workers,
        ) as extraction:
            with stage(
                logger,
                "images",
                "pdf.extract_images",
                page_count=self.pages_count,
            ) as image_stage:
                with ThreadPoolExecutor(max_workers=self.workers) as executor:
                    img_results = list(executor.map(
                        self._process_page_images,
                        range(self.pages_count),
                    ))
                images = [
                    item
                    for page_items in img_results
                    for item in page_items
                    if "image" in item
                ]
                image_failures = sum(
                    1
                    for page_items in img_results
                    for item in page_items
                    if "error" in item
                )
                image_stage.set(
                    extracted_images=len(images),
                    failed_images=image_failures,
                )

            with stage(
                logger,
                "tables",
                "pdf.extract_tables",
                page_count=self.pages_count,
            ) as table_stage:
                with ThreadPoolExecutor(max_workers=self.workers) as executor:
                    table_results = list(executor.map(
                        self._process_page_tables,
                        range(self.pages_count),
                    ))
                table_count = sum(
                    len(item.get("tables", []))
                    for item in table_results
                )
                table_failures = sum(
                    1 for item in table_results if "error" in item
                )
                table_stage.set(
                    extracted_tables=table_count,
                    failed_pages=table_failures,
                )
            extraction.set(
                extracted_images=len(images),
                extracted_tables=table_count,
            )
        valid_images = [item for item in images if "image" in item]
        return valid_images, table_results

    def extract_text_page(self, page_index):
        with fitz.open(self.pdf_path) as doc:
            return doc[page_index].get_text()

    def _extract_text_page_safe(self, page_index):
        try:
            return {"page": page_index + 1, "text": self.extract_text_page(page_index)}
        except (ValueError, RuntimeError, OSError) as exc:
            return {"page": page_index + 1, "text": "", "error": exc}

    def extract_structured(self, document_hash):
        result = ExtractionBatchResult()

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            text_results = list(executor.map(
                self._extract_text_page_safe,
                range(self.pages_count),
            ))
            image_results = list(executor.map(
                self._process_page_images,
                range(self.pages_count),
            ))
            table_results = list(executor.map(
                self._process_page_tables,
                range(self.pages_count),
            ))

        for text_result in text_results:
            text = text_result["text"]
            page_index = text_result["page"] - 1
            if "error" in text_result:
                result.failures.append(
                    ExtractionFailure(
                        page=text_result["page"],
                        stage="text",
                        exception_type=type(text_result["error"]).__name__,
                        message="Page text extraction failed",
                    )
                )
            if text.strip():
                result.elements.append(
                    ExtractedElement(
                        document_id=document_hash,
                        page=page_index + 1,
                        element_type="text",
                        ordinal=0,
                        content=text.strip(),
                    )
                )

        for page_index, table_page in enumerate(table_results):
            if "error" in table_page:
                result.failures.append(
                    ExtractionFailure(
                        page=table_page["page"],
                        stage="table",
                        exception_type=type(table_page["error"]).__name__,
                        message="Page table extraction failed",
                    )
                )
            for table_ordinal, table in enumerate(table_page["tables"]):
                if not table:
                    continue
                width = max((len(row) for row in table), default=0)
                normalized = [
                    row + [None] * (width - len(row))
                    for row in table
                ]
                from pdf_assistant.indexing import table_to_markdown

                content = table_to_markdown(normalized)
                if content:
                    result.elements.append(
                        ExtractedElement(
                            document_id=document_hash,
                            page=page_index + 1,
                            element_type="table",
                            ordinal=table_ordinal,
                            content=content,
                        )
                    )

        image_ordinal = 0
        seen_image_hashes = set()
        for page_items in image_results:
            for item in page_items:
                if "error" in item:
                    result.warnings.append(
                        ExtractionWarning(
                            page=item["page"],
                            stage="image",
                            message=type(item["error"]).__name__,
                        )
                    )
                    continue
                if "image" not in item:
                    continue
                pil_image = item["image"]
                buffer = io.BytesIO()
                pil_image.save(buffer, format="PNG")
                image_bytes = buffer.getvalue()
                import hashlib

                image_hash = hashlib.sha256(image_bytes).hexdigest()
                if image_hash in seen_image_hashes:
                    continue
                seen_image_hashes.add(image_hash)
                result.elements.append(
                    ExtractedElement(
                        document_id=document_hash,
                        page=item["page"],
                        element_type="image",
                        ordinal=image_ordinal,
                        image=pil_image,
                        asset_id=asset_id(
                            document_hash,
                            item["page"],
                            image_ordinal,
                        ),
                    )
                )
                image_ordinal += 1

        return result
