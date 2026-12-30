"""Retrieval contracts and tenant-safe Chroma retrieval."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Protocol

from langchain_core.documents import Document

from .logging import stage

logger = logging.getLogger("pdf_assistant.retrieval")


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    k: int = 10
    candidate_k: int = 30
    confidence_threshold: float = 0.0
    use_mmr: bool = False
    mmr_lambda: float = 0.5


@dataclass(frozen=True, slots=True)
class SourceCitation:
    document_id: str
    file_name: str
    page: int
    element_type: Literal["text", "table", "image", "ocr"]
    element_id: str
    quote: str | None = None
    asset_id: str | None = None
    section: str | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    document: Document
    rank: int
    lexical_score: float


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        tenant_id: str,
        document_ids: tuple[str, ...] = (),
        page: int | None = None,
    ) -> list[RetrievedDocument]:
        ...


def _metadata_filter(
    tenant_id: str,
    document_ids: tuple[str, ...],
    page: int | None,
) -> dict:
    if page is not None:
        return {"page": page}
    if len(document_ids) == 1:
        return {"document_id": document_ids[0]}
    return {}


def lexical_score(query: str, content: str) -> float:
    query_terms = {term.lower() for term in query.split() if len(term) >= 3}
    if not query_terms:
        return 0.0
    content_terms = {term.strip(".,;:!?()[]{}").lower()
                     for term in content.split()}
    return len(query_terms & content_terms) / len(query_terms)


class ChromaRetriever:
    def __init__(
        self,
        vector_store,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.config = config or RetrievalConfig()

    def retrieve(
        self,
        query: str,
        tenant_id: str,
        document_ids: tuple[str, ...] = (),
        page: int | None = None,
    ) -> list[RetrievedDocument]:
        with stage(
            logger,
            "retrieval",
            "retrieval.search",
            tenant_id=tenant_id,
            document_count=len(document_ids),
            page=page,
            use_mmr=self.config.use_mmr,
        ) as retrieval_stage:
            if not tenant_id:
                raise ValueError("tenant_id is required for retrieval")

            filters = _metadata_filter(tenant_id, document_ids, page)
            if self.config.use_mmr:
                documents = self.vector_store.max_marginal_relevance_search(
                    query,
                    k=self.config.k,
                    fetch_k=self.config.candidate_k,
                    lambda_mult=self.config.mmr_lambda,
                    filter=filters,
                )
            else:
                documents = self.vector_store.similarity_search(
                    query,
                    k=self.config.candidate_k,
                    filter=filters,
                )

            ranked = list(documents)
            allowed_document_ids = set(document_ids)
            ranked = [
                document
                for document in ranked
                if (
                    document.metadata.get("tenant_id") == tenant_id
                    and (
                        not allowed_document_ids
                        or document.metadata.get("document_id")
                        in allowed_document_ids
                    )
                )
            ]
            if page is not None:
                ranked = [
                    document
                    for document in ranked
                    if int(document.metadata.get("page", 0)) == page
                ]
            if not self.config.use_mmr:
                ranked = ranked[:self.config.k]

            result = [
                RetrievedDocument(
                    document=document,
                    rank=index,
                    lexical_score=lexical_score(query, document.page_content),
                )
                for index, document in enumerate(ranked)
            ]
            retrieval_stage.set(
                candidate_count=len(documents),
                returned_count=len(result),
                retrieved_pages=sorted({
                    int(item.document.metadata.get("page", 1))
                    for item in result
                }),
            )
            return result


def rerank_documents(
    query: str,
    candidates: Iterable[RetrievedDocument],
    k: int,
) -> list[RetrievedDocument]:
    reranked = list(candidates)
    return [
        RetrievedDocument(
            document=candidate.document,
            rank=index,
            lexical_score=candidate.lexical_score,
        )
        for index, candidate in enumerate(reranked[:k])
    ]
