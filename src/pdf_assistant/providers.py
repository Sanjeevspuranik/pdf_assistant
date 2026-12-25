"""Provider-neutral chat and embedding protocol adapters."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage

from .exceptions import ProviderError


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
        last_error: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                return self._chat.invoke(messages)
            except Exception as exc:  # noqa: BLE001 - provider boundary
                last_error = exc
        raise ProviderError("Chat provider request failed") from last_error

    def stream(self, messages: list[BaseMessage]) -> Iterator[AIMessage]:
        try:
            yield from self._chat.stream(messages)
        except Exception as exc:
            raise ProviderError("Chat provider streaming failed") from exc
