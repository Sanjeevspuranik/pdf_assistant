import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from pdf_assistant import PDFAssistantConfig
from pdf_assistant.exceptions import PDFValidationError, ProviderError
from pdf_assistant.providers import OpenAIChatProvider
from pdf_assistant.validation import validate_pdf


class FakeFailingChat:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        raise ConnectionError("temporary provider failure")


class FakeRecoveringChat:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.calls += 1
        if self.calls < 3:
            raise ConnectionError("temporary provider failure")
        return AIMessage(content="Recovered")


class ValidationProviderTests(unittest.TestCase):
    def test_validate_pdf_accepts_generated_pdf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "valid.pdf"
            with fitz.open() as pdf:
                pdf.new_page(width=300, height=300)
                pdf.save(pdf_path)

            data, page_count = validate_pdf(
                pdf_path,
                max_bytes=1024 * 1024,
                max_pages=10,
            )

            self.assertTrue(data.startswith(b"%PDF"))
            self.assertEqual(page_count, 1)

    def test_validate_pdf_rejects_non_pdf_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "not-a-pdf.pdf"
            pdf_path.write_text("This is not a PDF", encoding="utf-8")

            with self.assertRaises(PDFValidationError):
                validate_pdf(
                    pdf_path,
                    max_bytes=1024 * 1024,
                    max_pages=10,
                )

    def test_validate_pdf_rejects_size_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "large.pdf"
            pdf_path.write_bytes(b"%PDF-" + (b"x" * 1024))

            with self.assertRaises(PDFValidationError):
                validate_pdf(
                    pdf_path,
                    max_bytes=128,
                    max_pages=10,
                )

    def test_validate_pdf_rejects_page_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "many-pages.pdf"
            with fitz.open() as pdf:
                pdf.new_page()
                pdf.new_page()
                pdf.save(pdf_path)

            with self.assertRaises(PDFValidationError):
                validate_pdf(
                    pdf_path,
                    max_bytes=1024 * 1024,
                    max_pages=1,
                )

    def test_provider_retries_then_recovers(self):
        provider = object.__new__(OpenAIChatProvider)
        provider.retries = 2
        provider._chat = FakeRecoveringChat()

        result = provider.invoke([])

        self.assertEqual(result.content, "Recovered")
        self.assertEqual(provider._chat.calls, 3)

    def test_provider_returns_typed_failure_after_retries(self):
        provider = object.__new__(OpenAIChatProvider)
        provider.retries = 1
        provider._chat = FakeFailingChat()

        with self.assertRaises(ProviderError):
            provider.invoke([])

        self.assertEqual(provider._chat.calls, 2)

    def test_config_reads_security_limits(self):
        config = PDFAssistantConfig.from_env({
            "PDF_ASSISTANT_MAX_PAGES": "25",
            "PDF_ASSISTANT_PROVIDER_TIMEOUT_SECONDS": "12",
            "PDF_ASSISTANT_PROVIDER_RETRIES": "3",
        })

        self.assertEqual(config.max_pages, 25)
        self.assertEqual(config.provider_timeout_seconds, 12)
        self.assertEqual(config.provider_retries, 3)


if __name__ == "__main__":
    unittest.main()
