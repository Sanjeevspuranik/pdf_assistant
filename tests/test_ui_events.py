import asyncio
import unittest

from pydantic import ValidationError

from pdf_assistant.events import (
    AnswerCompletePayload,
    AnswerDeltaPayload,
    IngestionProgressPayload,
    SourceCitation,
    SourceCitationPayload,
    UIEvent,
)
from pdf_assistant.ui.sink import InMemoryUIEventSink


class UIEventTests(unittest.TestCase):
    def test_answer_delta_event_round_trip(self):
        event = UIEvent(
            event_type="answer_delta",
            conversation_id="conversation-1",
            document_ids=("document-1",),
            sequence_number=3,
            payload=AnswerDeltaPayload(delta="Hello"),
        )

        restored = UIEvent.model_validate_json(event.model_dump_json())

        self.assertEqual(restored.payload.delta, "Hello")
        self.assertEqual(restored.sequence_number, 3)
        self.assertEqual(restored.document_ids, ("document-1",))

    def test_payload_kind_must_match_event_type(self):
        with self.assertRaises(ValidationError):
            UIEvent(
                event_type="answer_complete",
                conversation_id="conversation-1",
                payload=AnswerDeltaPayload(delta="Mismatch"),
            )

    def test_confidence_is_bounded(self):
        with self.assertRaises(ValidationError):
            AnswerCompletePayload(
                status="answered",
                confidence=1.2,
                answer_id="answer-1",
            )

    def test_source_citation_requires_positive_page(self):
        with self.assertRaises(ValidationError):
            SourceCitation(
                document_id="document-1",
                file_name="manual.pdf",
                page=0,
                element_type="text",
                element_id="element-1",
            )

    def test_ingestion_progress_rejects_unknown_stage(self):
        with self.assertRaises(ValidationError):
            IngestionProgressPayload(
                document_id="document-1",
                file_name="manual.pdf",
                stage="unknown",
                completed=0,
                total=1,
            )

    def test_in_memory_sink_collects_events(self):
        sink = InMemoryUIEventSink()
        event = UIEvent(
            event_type="source_citation",
            conversation_id="conversation-1",
            payload=SourceCitationPayload(
                sources=(
                    SourceCitation(
                        document_id="document-1",
                        file_name="manual.pdf",
                        page=3,
                        element_type="text",
                        element_id="element-1",
                        quote="Warranty terms",
                    ),
                )
            ),
        )

        asyncio.run(sink.emit(event))

        self.assertEqual(len(sink.events), 1)
        self.assertEqual(sink.events[0].payload.sources[0].page, 3)


if __name__ == "__main__":
    unittest.main()
