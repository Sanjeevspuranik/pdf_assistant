"""Provider-neutral chat and embedding protocol adapters."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage

from .exceptions import ProviderError
from .logging import stage

logger = logging.getLogger("pdf_assistant.provider")


class ChatProvider(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        ...

    def stream(self, messages: list[BaseMessage]) -> Iterator[AIMessage]:
        ...


class OpenAIChatProvider:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        temperature: float = 0.0,
        timeout: float | None = None,
        retries: int = 2,
    ) -> None:
        from langchain_openai import ChatOpenAI

        options: dict = {
            "model": model,
            "temperature": temperature,
        }
        if api_key:
            options["api_key"] = api_key
        if timeout is not None:
            options["timeout"] = timeout
        self._chat = ChatOpenAI(**options)
        self.retries = retries

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        with stage(
            logger,
            "generation",
            "provider.openai.invoke",
            model=getattr(self._chat, "model_name", "unknown"),
            max_attempts=self.retries + 1,
        ) as provider_stage:
            last_error: Exception | None = None
            for attempt in range(1, self.retries + 2):
                try:
                    response = self._chat.invoke(messages)
                    provider_stage.set(
                        attempt=attempt,
                        response_characters=len(str(response.content)),
                    )
                    return response
                except Exception as exc:  # noqa: BLE001 - provider boundary
                    last_error = exc
                    logger.log(
                        logging.WARNING,
                        "provider.openai.retry",
                        extra={
                            "event": "provider.openai.retry",
                            "stage": "generation",
                            "attempt": attempt,
                            "max_attempts": self.retries + 1,
                            "error_type": type(exc).__name__,
                        },
                    )
            provider_stage.set(attempt=self.retries + 1)
            raise ProviderError("Chat provider request failed") from last_error

    def stream(self, messages: list[BaseMessage]) -> Iterator[AIMessage]:
        with stage(
            logger,
            "generation",
            "provider.openai.stream",
            model=getattr(self._chat, "model_name", "unknown"),
        ) as provider_stage:
            chunks = 0
            try:
                for chunk in self._chat.stream(messages):
                    chunks += 1
                    yield chunk
            except Exception as exc:
                raise ProviderError(
                    "Chat provider streaming failed"
                ) from exc
            finally:
                provider_stage.set(chunks=chunks)
