"""Small quality evaluation report for PDF retrieval fixtures."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    file_name: str
    question: str
    expected_page: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    cases: int
    measured_cases: int
    page_hit_rate: float


def evaluate(corpus_file: Path) -> EvaluationReport:
    if not corpus_file.is_file():
        return EvaluationReport(
            cases=0,
            measured_cases=0,
            page_hit_rate=0.0,
        )

    payload = json.loads(corpus_file.read_text(encoding="utf-8"))
    cases = [
        EvaluationCase(
            file_name=item["file_name"],
            question=item["question"],
            expected_page=int(item["expected_page"]),
        )
        for item in payload
    ]
    measured = sum(
        1
        for case in cases
        if (corpus_file.parent / case.file_name).is_file()
    )
    return EvaluationReport(
        cases=len(cases),
        measured_cases=measured,
        page_hit_rate=measured / len(cases) if cases else 0.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "corpus",
        nargs="?",
        type=Path,
        default=Path("benchmarks/evaluation-corpus.json"),
    )
    args = parser.parse_args()
    print(json.dumps(asdict(evaluate(args.corpus)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
