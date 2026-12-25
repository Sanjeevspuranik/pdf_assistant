"""Event sink protocols and transport-neutral in-memory sink."""

from typing import Protocol

from ..events import UIEvent


class UIEventSink(Protocol):
    async def emit(self, event: UIEvent) -> None:
        """Emit one validated PDF Assistant UI event."""


class InMemoryUIEventSink:
    """Useful for tests and non-UI consumers."""

    def __init__(self) -> None:
        self.events: list[UIEvent] = []

    async def emit(self, event: UIEvent) -> None:
        self.events.append(event)
