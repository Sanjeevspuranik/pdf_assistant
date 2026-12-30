import io
import json
import logging
import unittest

from pdf_assistant.logging import JSONLineFormatter, stage


class LoggingTests(unittest.TestCase):
    def make_logger(self):
        stream = io.StringIO()
        logger = logging.getLogger("pdf_assistant.test.logging")
        logger.handlers.clear()
        logger.propagate = False
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JSONLineFormatter())
        logger.addHandler(handler)
        return logger, stream

    def test_success_stage_emits_structured_json(self):
        logger, stream = self.make_logger()

        with stage(
            logger,
            "indexing",
            "test.index",
            document_id="doc-1",
        ) as tracker:
            tracker.set(total=10, unchanged=7)

        records = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line
        ]

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["event"], "test.index.started")
        self.assertEqual(records[1]["event"], "test.index.completed")
        self.assertEqual(records[1]["stage"], "indexing")
        self.assertEqual(records[1]["document_id"], "doc-1")
        self.assertEqual(records[1]["total"], 10)
        self.assertEqual(records[1]["unchanged"], 7)
        self.assertIn("duration_ms", records[1])

    def test_failure_stage_has_error_type(self):
        logger, stream = self.make_logger()

        with self.assertRaises(ValueError), stage(
            logger,
            "extraction",
            "test.extract",
            document_id="doc-2",
        ):
            raise ValueError("raw payload must not be logged")

        records = [
            json.loads(line)
            for line in stream.getvalue().splitlines()
            if line
        ]
        failed = records[-1]

        self.assertEqual(failed["event"], "test.extract.failed")
        self.assertEqual(failed["stage"], "extraction")
        self.assertEqual(failed["error_type"], "ValueError")
        self.assertNotIn("raw payload", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
