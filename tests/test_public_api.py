import asyncio
import unittest
from pathlib import Path

from pydantic import ValidationError

from pdf_assistant.api import AnswerResult, IndexResult, PDFAssistant
from pdf_assistant.exceptions import PDFIngestionError


class PublicAPITests(unittest.TestCase):
    def test_answer_result_is_validated(self):
        result = AnswerResult(
            text="The warranty lasts two years.",
            status="answered",
            confidence=0.9,
            answer_id="answer-1",
        )

        self.assertEqual(result.status, "answered")
        self.assertEqual(result.confidence, 0.9)

    def test_answer_result_rejects_invalid_confidence(self):
        with self.assertRaises(ValidationError):
            AnswerResult(
                text="Answer",
                status="answered",
                confidence=1.5,
                answer_id="answer-1",
            )

    def test_index_result_tracks_pdf_counts(self):
        result = IndexResult(
            document_id="doc-1",
            file_name="manual.pdf",
            page_count=12,
            image_count=3,
            table_count=2,
        )

        self.assertEqual(result.page_count, 12)
        self.assertEqual(result.image_count, 3)

    def test_index_rejects_missing_pdf(self):
        assistant = PDFAssistant(
            Path("does-not-exist.pdf"),
        )
        try:
            with self.assertRaises(PDFIngestionError):
                assistant.index()
        finally:
            assistant.close()

    def test_streaming_events_include_delta_complete_and_status(self):
        assistant = object.__new__(PDFAssistant)
        assistant.closed = False
        assistant.cancelled = False
        assistant.conversation_id = "conversation-1"
        assistant.document_id = "document-1"
        assistant.file_name = "manual.pdf"

        assistant.ask = lambda question: AnswerResult(
            text="A complete answer.",
            status="answered",
            confidence=0.8,
            answer_id="answer-1",
            sources=(),
            relevant_pages=(2,),
        )

        async def collect():
            return [
                event
                async for event in assistant.astream_events(
                    "What is it?",
                    chunk_size=5,
                )
            ]

        events = asyncio.run(collect())
        event_types = [event.event_type for event in events]

        self.assertIn("answer_delta", event_types)
        self.assertIn("answer_complete", event_types)
        self.assertIn("context_status", event_types)
        self.assertIn("page_preview", event_types)
        self.assertGreater(len(events), 3)

    def test_streaming_events_keep_sequence_numbers_ordered(self):
        assistant = object.__new__(PDFAssistant)
        assistant.closed = False
        assistant.cancelled = False
        assistant.conversation_id = "conversation-1"
        assistant.document_id = "document-1"
        assistant.file_name = "manual.pdf"
        assistant.ask = lambda question: AnswerResult(
            text="Answer",
            status="answered",
            confidence=1.0,
            answer_id="answer-1",
        )

        async def collect():
            return [
                event
                async for event in assistant.astream_events(
                    "Question",
                    chunk_size=2,
                )
            ]

        events = asyncio.run(collect())
        self.assertEqual(
            [event.sequence_number for event in events],
            list(range(len(events))),
        )

    def test_answer_without_sources_is_insufficient_context(self):
        result = AnswerResult(
            text="No matching context was found.",
            status="insufficient_context",
            confidence=0.0,
            answer_id="answer-2",
        )

        self.assertEqual(result.status, "insufficient_context")
        self.assertFalse(result.sources)


if __name__ == "__main__":
    unittest.main()
