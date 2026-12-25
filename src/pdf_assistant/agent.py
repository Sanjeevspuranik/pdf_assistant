"""LangGraph agent for retrieval and source-grounded PDF answers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph, add_messages

from .providers import ChatProvider
from .retrieval import (
    RetrievedDocument,
    Retriever,
    lexical_score,
    rerank_documents,
)
from .tools import PDFDocumentTools

Intent = Literal[
    "document_question",
    "page_lookup",
    "clarification",
]

AnswerStatus = Literal[
    "answered",
    "insufficient_context",
    "clarification_needed",
]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    tenant_id: str
    document_ids: tuple[str, ...]
    page: int | None
    intent: Intent
    retrieval_query: str
    context_docs: list[object]
    relevant_images: list[dict]
    sources: list[dict]
    answer_status: AnswerStatus
    clarification: str | None


@dataclass(frozen=True, slots=True)
class AgentConfig:
    tenant_id: str = "default"
    retriever_k: int = 3
    confidence_threshold: float = 0.0
    system_prompt: str = (
        "Answer only from the provided PDF context. "
        "When the context is insufficient, say that it is insufficient "
        "and ask for a focused question. Cite page numbers."
    )


class PDFAgent:
    def __init__(
        self,
        retriever: Retriever,
        chat_provider: ChatProvider,
        all_pil_images: list[dict] | None = None,
        tools: PDFDocumentTools | None = None,
        config: AgentConfig | None = None,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self.retriever = retriever
        self.chat_provider = chat_provider
        self.all_pil_images = all_pil_images or []
        self.tools = tools
        self.config = config or AgentConfig()

        workflow = StateGraph(AgentState)
        workflow.add_node("route", self.route)
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("page_lookup", self.page_lookup)
        workflow.add_node("rerank", self.rerank)
        workflow.add_node("generate", self.generate)
        workflow.add_node("validate", self.validate_citations)
        workflow.add_node("fallback", self.fallback)

        workflow.set_entry_point("route")
        workflow.add_conditional_edges(
            "route",
            self.route_edge,
            {
                "retrieve": "retrieve",
                "page_lookup": "page_lookup",
                "fallback": "fallback",
            },
        )
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("page_lookup", "generate")
        workflow.add_edge("generate", "validate")
        workflow.add_edge("validate", END)
        workflow.add_edge("fallback", END)

        self.app = workflow.compile(
            checkpointer=checkpointer or InMemorySaver()
        )

    def _last_question(self, state: AgentState) -> str:
        for message in reversed(state.get("messages", [])):
            if isinstance(message, HumanMessage):
                return str(message.content)
        return ""

    def route(self, state: AgentState) -> dict:
        question = self._last_question(state)
        normalized = question.lower().strip()
        page_match = re.search(
            r"\b(?:page|pg\.?)\s*(\d+)\b",
            normalized,
        )
        if page_match:
            return {
                "intent": "page_lookup",
                "retrieval_query": question,
                "page": int(page_match.group(1)),
            }
        if not normalized:
            return {
                "intent": "clarification",
                "retrieval_query": "",
                "clarification": "Ask a question about the active PDF.",
            }
        return {
            "intent": "document_question",
            "retrieval_query": question,
            "page": None,
        }

    def route_edge(self, state: AgentState) -> str:
        intent = state.get("intent", "document_question")
        if intent == "page_lookup":
            return "page_lookup"
        if intent == "clarification":
            return "fallback"
        return "retrieve"

    def retrieve(self, state: AgentState) -> dict:
        query = state.get("retrieval_query") or self._last_question(state)
        tenant_id = state.get("tenant_id", self.config.tenant_id)
        document_ids = tuple(state.get("document_ids", ()))
        page = state.get("page")
        candidates = self.retriever.retrieve(
            query=query,
            tenant_id=tenant_id,
            document_ids=document_ids,
            page=page,
        )
        pages = {
            int(candidate.document.metadata.get("page", 1))
            for candidate in candidates
        }
        images = [
            image
            for image in self.all_pil_images
            if int(image.get("page", 0)) in pages
        ]
        return {
            "context_docs": [
                candidate.document
                for candidate in candidates
            ],
            "relevant_images": images,
        }

    def rerank(self, state: AgentState) -> dict:
        candidates = [
            RetrievedDocument(
                document=document,
                rank=index,
                lexical_score=lexical_score(
                    state.get("retrieval_query", ""),
                    document.page_content,
                ),
            )
            for index, document in enumerate(state.get("context_docs", []))
        ]
        reranked = rerank_documents(
            state.get("retrieval_query", ""),
            candidates,
            self.config.retriever_k,
        )
        return {
            "context_docs": [
                candidate.document
                for candidate in reranked
            ],
        }

    def page_lookup(self, state: AgentState) -> dict:
        tenant_id = state.get("tenant_id", self.config.tenant_id)
        document_ids = tuple(state.get("document_ids", ()))
        page = state.get("page")
        if not document_ids or not page or self.tools is None:
            return {
                "context_docs": [],
                "relevant_images": [],
                "answer_status": "insufficient_context",
            }

        try:
            result = self.tools.get_page_text(
                tenant_id,
                document_ids[0],
                page,
            )
        except (PermissionError, ValueError):
            return {
                "context_docs": [],
                "relevant_images": [],
                "answer_status": "insufficient_context",
            }

        from langchain_core.documents import Document

        document = Document(
            page_content=result.text,
            metadata={
                "tenant_id": tenant_id,
                "document_id": document_ids[0],
                "page": page,
                "type": "text",
                "source": "page_lookup",
            },
        )
        return {
            "context_docs": [document],
            "relevant_images": [
                image
                for image in self.all_pil_images
                if int(image.get("page", 0)) == page
            ],
            "answer_status": "answered" if result.text else "insufficient_context",
        }

    def generate(self, state: AgentState) -> dict:
        context_docs = state.get("context_docs", [])
        if not context_docs:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "The PDF does not contain enough context to answer "
                            "that question. Please ask a more specific question "
                            "or select a page."
                        )
                    )
                ],
                "answer_status": "insufficient_context",
            }

        context = "\n\n".join(
            (
                f"[Page {document.metadata.get('page', '?')}] "
                f"{document.page_content}"
            )
            for document in context_docs
        )
        messages: list[BaseMessage] = [
            SystemMessage(content=self.config.system_prompt),
            HumanMessage(
                content=f"Context:\n{context}\n\nQuestion:\n"
                        f"{self._last_question(state)}"
            ),
        ]
        response = self.chat_provider.invoke(messages)
        if not isinstance(response, AIMessage):
            response = AIMessage(content=str(response.content))
        return {
            "messages": [response],
            "answer_status": "answered",
        }

    def validate_citations(self, state: AgentState) -> dict:
        context_docs = state.get("context_docs", [])
        sources = []
        for document in context_docs:
            metadata = document.metadata
            page = int(metadata.get("page", 1))
            element_type = metadata.get("type", "text")
            if element_type not in {"text", "table", "image", "ocr"}:
                element_type = "text"
            sources.append({
                "document_id": metadata.get("document_id", ""),
                "file_name": metadata.get("file_name", "PDF"),
                "page": page,
                "element_type": element_type,
                "element_id": metadata.get("element_id", ""),
                "quote": document.page_content[:240],
                "asset_id": metadata.get("asset_id"),
            })
        return {
            "sources": sources,
            "answer_status": (
                state.get("answer_status", "insufficient_context")
            ),
        }

    def fallback(self, state: AgentState) -> dict:
        clarification = state.get(
            "clarification",
            "Please ask a question about the active PDF.",
        )
        return {
            "messages": [AIMessage(content=clarification)],
            "answer_status": "clarification_needed",
            "sources": [],
        }
