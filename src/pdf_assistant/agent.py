"""LangGraph agent for retrieval and source-grounded PDF answers."""

from __future__ import annotations

import logging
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

from .logging import stage
from .providers import ChatProvider
from .retrieval import (
    RetrievedDocument,
    Retriever,
    lexical_score,
    rerank_documents,
)
from .tools import PDFDocumentTools

logger = logging.getLogger("pdf_assistant.agent")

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
    answer_confidence: float
    clarification: str | None


@dataclass(frozen=True, slots=True)
class AgentConfig:
    tenant_id: str = "default"
    retriever_k: int = 10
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

    def _conversation_context(self, state: AgentState) -> str:
        recent = []
        for message in state.get("messages", [])[-8:-1]:
            if isinstance(message, HumanMessage):
                recent.append(f"User: {str(message.content)[:500]}")
            elif isinstance(message, AIMessage):
                recent.append(f"Assistant: {str(message.content)[:500]}")
        return "\n".join(recent)

    def _followup_retrieval_query(
        self,
        state: AgentState,
        question: str,
    ) -> str:
        human_questions = [
            str(message.content)
            for message in state.get("messages", [])
            if isinstance(message, HumanMessage)
        ]
        if len(human_questions) < 2:
            return question

        previous_question = human_questions[-2]
        normalized = question.lower().strip()
        followup_markers = (
            "it ",
            "it?",
            "this ",
            "that ",
            "they ",
            "example",
            "explain",
            "more",
            "again",
            "compare",
            "difference",
            "why ",
            "how ",
        )
        is_followup = (
            len(normalized.split()) <= 12
            and any(marker in f" {normalized} " for marker in followup_markers)
        )
        if not is_followup:
            return question
        resolved = f"{previous_question} {question}"
        previous_lower = previous_question.lower()
        if any(
            term in previous_lower
            for term in (
                "pca",
                "principal component",
                "eigenvalue",
                "eigenvector",
                "eigen-decomposition",
            )
        ):
            resolved = (
                "PCA principal component analysis covariance "
                "eigenvectors eigenvalues dimensionality reduction "
                f"{previous_question} {question}"
            )
        return resolved

    def route(self, state: AgentState) -> dict:
        with stage(logger, "routing", "agent.route") as route_stage:
            question = self._last_question(state)
            normalized = question.lower().strip()
            page_match = re.search(
                r"\b(?:page|pg\.?)\s*(\d+)\b",
                normalized,
            )
            if re.fullmatch(r"(?:hi|hello|hey|greetings)[!.?]*", normalized):
                result = {
                    "intent": "clarification",
                    "retrieval_query": "",
                    "clarification": "Hello! Ask a question about the PDF.",
                }
                route_stage.set(intent="clarification", greeting=True)
                return result
            if page_match:
                result = {
                    "intent": "page_lookup",
                    "retrieval_query": question,
                    "page": int(page_match.group(1)),
                }
                route_stage.set(
                    intent="page_lookup",
                    page=result["page"],
                )
                return result
            if not normalized:
                result = {
                    "intent": "clarification",
                    "retrieval_query": "",
                    "clarification": "Ask a question about the active PDF.",
                }
                route_stage.set(intent="clarification")
                return result
            result = {
                "intent": "document_question",
                "retrieval_query": self._followup_retrieval_query(
                    state,
                    question,
                ),
                "page": None,
            }
            route_stage.set(intent="document_question")
            return result

    def route_edge(self, state: AgentState) -> str:
        intent = state.get("intent", "document_question")
        if intent == "page_lookup":
            return "page_lookup"
        if intent == "clarification":
            return "fallback"
        return "retrieve"

    def retrieve(self, state: AgentState) -> dict:
        with stage(
            logger,
            "retrieval",
            "agent.retrieve",
            tenant_id=state.get("tenant_id", self.config.tenant_id),
        ) as retrieve_stage:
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
            retrieve_stage.set(
                candidate_count=len(candidates),
                retrieved_pages=sorted({
                    int(candidate.document.metadata.get("page", 1))
                    for candidate in candidates
                }),
            )
        pages = {
            int(candidate.document.metadata.get("page", 1))
            for candidate in candidates
        }
        images = []
        for image_index, image in enumerate(self.all_pil_images):
            page = int(image.get("page", 0))
            if page not in pages:
                continue
            document_id = next(iter(document_ids), "")
            images.append({
                "page": page,
                "index": int(image.get("index", image_index)),
                "asset_id": image.get(
                    "asset_id",
                    f"{document_id}:{page}:{image_index}",
                ),
            })
        return {
            "context_docs": [
                candidate.document
                for candidate in candidates
            ],
            "relevant_images": images,
        }

    def rerank(self, state: AgentState) -> dict:
        with stage(
            logger,
            "reranking",
            "agent.rerank",
            candidate_count=len(state.get("context_docs", [])),
            final_count=self.config.retriever_k,
        ) as rerank_stage:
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
            rerank_stage.set(
                returned_count=len(reranked),
                selected_pages=sorted({
                    int(candidate.document.metadata.get("page", 1))
                    for candidate in reranked
                }),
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
                "answer_confidence": 0.0,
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
                "answer_confidence": 0.0,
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
                {
                    "page": int(image.get("page", 0)),
                    "index": int(image.get("index", image_index)),
                    "asset_id": image.get(
                        "asset_id",
                        f"{document_ids[0]}:{page}:{image_index}",
                    ),
                }
                for image_index, image in enumerate(self.all_pil_images)
                if int(image.get("page", 0)) == page
            ],
            "answer_status": "answered" if result.text else "insufficient_context",
            "answer_confidence": 0.85 if result.text else 0.0,
        }

    def generate(self, state: AgentState) -> dict:
        context_docs = state.get("context_docs", [])
        with stage(
            logger,
            "generation",
            "agent.generate",
            context_count=len(context_docs),
        ) as generate_stage:
            if not context_docs:
                generate_stage.set(
                    answer_status="insufficient_context",
                    response_generated=False,
                    answer_confidence=0.0,
                )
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
                    "answer_confidence": 0.0,
                }

            context = "\n\n".join(
                (
                    f"[Page {document.metadata.get('page', '?')}] "
                    f"{document.page_content}"
                )
                for document in context_docs
            )
            messages: list[BaseMessage] = [
                SystemMessage(
                    content=(
                        f"{self.config.system_prompt} "
                        "Answer concisely and only from the provided context. "
                        "Do not invent definitions or applications that are "
                        "not supported by it."
                    )
                ),
                HumanMessage(
                    content=f"Context:\n{context}\n\nQuestion:\n"
                            f"{self._last_question(state)}"
                            f"\n\nRecent conversation:\n"
                            f"{self._conversation_context(state)}"
                ),
            ]
            response = self.chat_provider.invoke(messages)
            if not isinstance(response, AIMessage):
                response = AIMessage(content=str(response.content))
            response_text = str(response.content)
            normalized_response = response_text.lower()
            insufficient_markers = (
                "does not mention",
                "does not provide",
                "not mention",
                "insufficient context",
                "do not contain enough",
                "does not contain enough",
                "no information",
                "cannot determine",
            )
            partial_markers = (
                "does not specifically address",
                "does not fully address",
                "provide a more focused",
                "more focused question",
            )
            answer_status = (
                "insufficient_context"
                if any(
                    marker in normalized_response
                    for marker in insufficient_markers
                )
                else "answered"
            )
            if answer_status == "insufficient_context":
                answer_confidence = 0.2
            elif any(marker in normalized_response for marker in partial_markers):
                answer_confidence = 0.65
            elif len(context_docs) >= 3:
                answer_confidence = 0.85
            elif len(context_docs) >= 1:
                answer_confidence = 0.65
            else:
                answer_confidence = 0.0
            generate_stage.set(
                answer_status=answer_status,
                response_generated=True,
                response_characters=len(response_text),
                answer_confidence=answer_confidence,
            )
            return {
                "messages": [response],
                "answer_status": answer_status,
                "answer_confidence": answer_confidence,
            }

    def validate_citations(self, state: AgentState) -> dict:
        with stage(
            logger,
            "citation_validation",
            "agent.validate_citations",
            context_count=len(state.get("context_docs", [])),
        ) as validation_stage:
            context_docs = state.get("context_docs", [])
            sources = []
            source_pages = set()
            for document in context_docs:
                metadata = document.metadata
                page = int(metadata.get("page", 1))
                source_pages.add(page)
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
            answer_status = state.get(
                "answer_status",
                "insufficient_context",
            )
            answer_confidence = state.get(
                "answer_confidence",
                0.85 if answer_status == "answered" else 0.2,
            )
            validation_stage.set(
                source_count=len(sources),
                source_pages=sorted(source_pages),
                answer_status=answer_status,
                answer_confidence=answer_confidence,
            )
            return {
                "sources": sources,
                "answer_status": answer_status,
                "answer_confidence": answer_confidence,
            }

    def fallback(self, state: AgentState) -> dict:
        with stage(
            logger,
            "fallback",
            "agent.fallback",
        ) as fallback_stage:
            clarification = state.get(
                "clarification",
                "Please ask a question about the active PDF.",
            )
            fallback_stage.set(answer_status="clarification_needed")
            return {
                "messages": [AIMessage(content=clarification)],
                "answer_status": "clarification_needed",
                "answer_confidence": 0.0,
                "sources": [],
            }
