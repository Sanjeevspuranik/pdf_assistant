"""Optional Streamlit adapter for PDF Assistant UI events."""

from collections.abc import Callable
from typing import Any

from ..events import (
    AnswerCompletePayload,
    AnswerDeltaPayload,
    ClarificationRequiredPayload,
    ContextStatusPayload,
    ErrorPayload,
    ImagePreviewPayload,
    IngestionCompletePayload,
    IngestionProgressPayload,
    PagePreviewPayload,
    SourceCitationPayload,
    TablePreviewPayload,
    UIEvent,
)


class StreamlitEventSink:
    def __init__(
        self,
        streamlit: Any,
        answer_container: Any | None = None,
        source_container: Any | None = None,
        progress_container: Any | None = None,
        asset_resolver: Callable[[str], Any] | None = None,
        page_resolver: Callable[[str, int], Any] | None = None,
        table_resolver: Callable[[str, int, str], Any] | None = None,
    ) -> None:
        self.st = streamlit
        self.answer_container = answer_container
        self.source_container = source_container
        self.progress_container = progress_container
        self.asset_resolver = asset_resolver
        self.page_resolver = page_resolver
        self.table_resolver = table_resolver
        self.answer_text = ""
        self._seen_event_ids: set[str] = set()

    async def emit(self, event: UIEvent) -> None:
        if event.event_id in self._seen_event_ids:
            return
        self._seen_event_ids.add(event.event_id)
        payload = event.payload

        if isinstance(payload, AnswerDeltaPayload):
            self.answer_text += payload.delta
            if self.answer_container is not None:
                self.answer_container.markdown(self.answer_text)

        elif isinstance(payload, AnswerCompletePayload):
            if self.answer_container is not None:
                self.answer_container.markdown(self.answer_text)
                status_label = payload.status.replace("_", " ").title()
                self.answer_container.caption(
                    f"Status: {status_label} | "
                    f"Confidence: {payload.confidence:.0%}"
                )

        elif isinstance(payload, SourceCitationPayload):
            if self.source_container is not None:
                with self.source_container.expander("Sources"):
                    for source in payload.sources:
                        label = f"{source.file_name} - Page {source.page}"
                        self.st.markdown(f"**{label}**")
                        if source.quote:
                            self.st.markdown(source.quote)

        elif isinstance(payload, PagePreviewPayload):
            if self.source_container is not None:
                with self.source_container.expander(
                    f"Page {payload.page} preview"
                ):
                    if self.page_resolver is not None:
                        page_asset = self.page_resolver(
                            payload.document_id,
                            payload.page,
                        )
                        if page_asset is not None:
                            self.st.image(
                                page_asset,
                                caption=f"Page {payload.page}",
                            )
                            return
                    self.st.info("Page preview is unavailable.")

        elif isinstance(payload, TablePreviewPayload):
            if self.source_container is not None:
                with self.source_container.expander(
                    payload.title or f"Table on page {payload.page}"
                ):
                    if self.table_resolver is not None:
                        table_asset = self.table_resolver(
                            payload.document_id,
                            payload.page,
                            payload.table_id,
                        )
                        if table_asset:
                            self.st.markdown(table_asset)
                            return
                    self.st.info("Table preview is unavailable.")

        elif isinstance(payload, ImagePreviewPayload):
            if self.source_container is not None:
                with self.source_container.expander(
                    payload.caption or f"Figure on page {payload.page}"
                ):
                    if self.asset_resolver is not None:
                        asset = self.asset_resolver(payload.asset_id)
                        if asset is not None:
                            self.st.image(
                                asset,
                                caption=f"Page {payload.page}",
                            )
                            return
                    self.st.info("Related image is unavailable.")

        elif isinstance(payload, ContextStatusPayload):
            if self.progress_container is not None:
                state = "insufficient context" if payload.insufficient_context else "context ready"
                message = f"{state}: {payload.source_count} sources"
                if hasattr(self.progress_container, "caption"):
                    self.progress_container.caption(message)

        elif isinstance(payload, ClarificationRequiredPayload):
            if self.answer_container is not None:
                self.answer_container.markdown(payload.question)
            for action in payload.suggested_actions:
                self.st.button(action)

        elif isinstance(payload, IngestionProgressPayload):
            if self.progress_container is not None:
                if payload.total:
                    progress = payload.completed / payload.total
                    message = (
                        payload.status_message
                        or f"{payload.stage}: {payload.completed}/{payload.total}"
                    )
                    if hasattr(self.progress_container, "progress"):
                        self.progress_container.progress(
                            min(max(progress, 0.0), 1.0),
                            text=message,
                        )
                    elif hasattr(self.progress_container, "update"):
                        self.progress_container.update(label=message)
                elif hasattr(self.progress_container, "update"):
                    self.progress_container.update(
                        label=payload.status_message or payload.stage,
                    )

        elif isinstance(payload, IngestionCompletePayload):
            if (
                self.progress_container is not None
                and hasattr(self.progress_container, "update")
            ):
                self.progress_container.update(
                    label="RAG Ready!",
                    state="complete",
                )

        elif (
            isinstance(payload, ErrorPayload)
            and self.answer_container is not None
        ):
            self.answer_container.error(payload.message)
