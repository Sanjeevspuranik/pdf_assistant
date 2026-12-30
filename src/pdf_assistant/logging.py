"""Structured stage logging for PDF Assistant."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import ClassVar


class JSONLineFormatter(logging.Formatter):
    """Render logs as machine-readable JSON lines."""

    RESERVED_FIELDS: ClassVar[set[str]] = {
        "args",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "log"),
            "stage": getattr(record, "stage", "unknown"),
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self.RESERVED_FIELDS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure a JSON-line logger once and return the package root logger."""
    root = logging.getLogger("pdf_assistant")
    root.setLevel(level.upper())
    root.propagate = False

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONLineFormatter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(JSONLineFormatter())
            handler.setLevel(level.upper())

    return root


def log_event(
    logger: logging.Logger,
    event: str,
    stage: str,
    level: int = logging.INFO,
    **fields,
) -> None:
    """Log a normalized event with only explicitly supplied metadata."""
    logger.log(
        level,
        event,
        extra={
            "event": event,
            "stage": stage,
            **fields,
        },
    )


class StageTracker:
    def __init__(self) -> None:
        self.fields: dict = {}

    def set(self, **fields) -> None:
        self.fields.update(fields)


@contextmanager
def stage(
    logger: logging.Logger,
    stage_name: str,
    event: str,
    **initial_fields,
) -> Iterator[StageTracker]:
    """Track start, success, and failure for one processing stage."""
    started = time.perf_counter()
    tracker = StageTracker()
    tracker.set(**initial_fields)

    log_event(
        logger,
        f"{event}.started",
        stage_name,
        **tracker.fields,
    )
    try:
        yield tracker
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        log_event(
            logger,
            f"{event}.failed",
            stage_name,
            level=logging.ERROR,
            duration_ms=elapsed_ms,
            error_type=type(exc).__name__,
            **tracker.fields,
        )
        raise
    else:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        log_event(
            logger,
            f"{event}.completed",
            stage_name,
            duration_ms=elapsed_ms,
            **tracker.fields,
        )
