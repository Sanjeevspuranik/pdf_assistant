"""Command-line entry points for PDF Assistant."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__


def _source_app_path() -> Path:
    return Path(__file__).resolve().parents[1] / "app.py"


def _installed_app_path() -> Path | None:
    try:
        import pdf_assistant.ui.streamlit_app as app_module
    except ImportError:
        return None
    module_file = getattr(app_module, "__file__", None)
    return Path(module_file) if module_file else None


def _launch_streamlit(extra_args: Sequence[str]) -> int:
    app_path = _source_app_path()
    if not app_path.exists():
        app_path = _installed_app_path() or app_path

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        *extra_args,
    ]
    return subprocess.call(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdf-assistant",
        description="PDF Assistant command-line interface",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subcommands = parser.add_subparsers(dest="command")
    subcommands.add_parser("ui", help="Launch the Streamlit interface")
    subcommands.add_parser("serve", help="Launch the Streamlit interface")
    subcommands.add_parser("info", help="Print package configuration status")

    index_parser = subcommands.add_parser(
        "index",
        help="Validate and index one PDF",
    )
    index_parser.add_argument("pdf", type=Path)
    index_parser.add_argument("--tenant", default="default")

    ask_parser = subcommands.add_parser(
        "ask",
        help="Ask a question about one PDF",
    )
    ask_parser.add_argument("pdf", type=Path)
    ask_parser.add_argument("question")
    ask_parser.add_argument("--tenant", default="default")

    evaluate_parser = subcommands.add_parser(
        "evaluate",
        help="Run the fixture extraction baseline",
    )
    evaluate_parser.add_argument(
        "fixtures",
        nargs="?",
        type=Path,
        default=Path("tests/fixtures"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)

    if args.command in {"ui", "serve"}:
        extra_args = unknown
        if argv is not None:
            commands = list(argv)
            index = (
                commands.index(args.command)
                if args.command in commands
                else -1
            )
            if index >= 0:
                extra_args = list(argv)[index + 1 :]
        return _launch_streamlit(extra_args)

    if args.command == "info":
        from .config import PDFAssistantConfig

        config = PDFAssistantConfig.from_env()
        print(f"pdf-assistant {__version__}")
        print(f"Model: {config.openai_model}")
        print(f"Embedding: {config.embedding_model}")
        print(f"Chroma: {config.chroma_path}")
        print(f"Workers: {config.workers}")
        print("API key: configured" if config.get_api_key() else "API key: missing")
        return 0

    if args.command == "index":
        from .api import PDFAssistant

        assistant = PDFAssistant(
            args.pdf,
            tenant_id=args.tenant,
        )
        try:
            result = assistant.index()
            print(f"Indexed {result.file_name}")
            print(f"Document ID: {result.document_id}")
            print(f"Pages: {result.page_count}")
            print(f"Images: {result.image_count}")
            print(f"Tables: {result.table_count}")
            return 0
        finally:
            assistant.close()

    if args.command == "ask":
        from .api import PDFAssistant

        config = None
        from .config import PDFAssistantConfig

        config = PDFAssistantConfig.from_env()
        assistant = PDFAssistant.open(
            args.pdf,
            config=config,
            tenant_id=args.tenant,
        )
        try:
            result = assistant.ask(args.question)
            print(result.text)
            if result.sources:
                print("\nSources:")
                for source in result.sources:
                    print(f"- Page {source.page}: {source.quote or source.element_type}")
            return 0
        finally:
            assistant.close()

    if args.command == "evaluate":
        from subprocess import run

        baseline = Path(__file__).resolve().parents[2] / "benchmarks" / "baseline.py"
        if not baseline.is_file():
            print("Baseline script is unavailable.")
            return 1
        completed = run(
            [sys.executable, str(baseline), str(args.fixtures)],
            check=False,
        )
        return completed.returncode

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
