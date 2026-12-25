import unittest

from pdf_assistant.cli import build_parser


class CLITests(unittest.TestCase):
    def test_parser_accepts_ui_and_info(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["ui"]).command, "ui")
        self.assertEqual(parser.parse_args(["info"]).command, "info")

    def test_parser_accepts_all_commands(self):
        parser = build_parser()

        self.assertEqual(parser.parse_args(["serve"]).command, "serve")
        self.assertEqual(
            parser.parse_args(["index", "manual.pdf"]).command,
            "index",
        )
        self.assertEqual(
            parser.parse_args([
                "ask",
                "manual.pdf",
                "What is the warranty?",
            ]).command,
            "ask",
        )
        self.assertEqual(
            parser.parse_args(["evaluate", "tests/fixtures"]).command,
            "evaluate",
        )


if __name__ == "__main__":
    unittest.main()
