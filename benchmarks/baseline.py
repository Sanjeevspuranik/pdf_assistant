"""Lightweight extraction baseline for the PDF Assistant package foundation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pymupdf as fitz


def measure(path: Path) -> dict[str, object]:
    started = time.perf_counter()
    page_count = 0
    text_characters = 0

    with fitz.open(path) as document:
        page_count = len(document)
        for page in document:
            text_characters += len(page.get_text())

    elapsed = time.perf_counter() - started
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "pages": page_count,
        "text_characters": text_characters,
        "seconds": round(elapsed, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "fixtures",
        nargs="?",
        type=Path,
        default=Path("tests/fixtures"),
    )
    args = parser.parse_args()

    paths = sorted(
        path
        for path in args.fixtures.glob("*.pdf")
        if path.is_file()
    )
    if not paths:
        fallback = Path("temp.pdf")
        if fallback.is_file():
            paths = [fallback]
    if not paths:
        print(f"No PDF fixtures found in {args.fixtures}")
        return 1

    print(json.dumps([measure(path) for path in paths], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
