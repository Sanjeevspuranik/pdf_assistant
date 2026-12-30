"""Compatibility facade for the current top-level Streamlit application."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from .agent import AgentConfig, PDFAgent
from .providers import OpenAIChatProvider
from .retrieval import ChromaRetriever, RetrievalConfig
from .tools import PDFDocumentTools


class PDFAssistantGraph:
    def __init__(
        self,
        vector_db,
        all_pil_images,
        tenant_id: str = "default",
        document_ids: tuple[str, ...] = (),
        pdf_path: str | None = None,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        checkpointer: InMemorySaver | None = None,
        retrieval_config: RetrievalConfig | None = None,
        provider_timeout: float | None = None,
        provider_retries: int = 2,
    ) -> None:
        retriever = ChromaRetriever(
            vector_db,
            retrieval_config or RetrievalConfig(
                k=10,
                candidate_k=30,
                use_mmr=False,
            ),
        )
        provider = OpenAIChatProvider(
            model=model,
            api_key=api_key,
            timeout=provider_timeout,
            retries=provider_retries,
        )
        tools = PDFDocumentTools(
            pdf_path=pdf_path,
            document_id=document_ids[0] if document_ids else None,
            tenant_id=tenant_id,
        )
        self.agent = PDFAgent(
            retriever=retriever,
            chat_provider=provider,
            all_pil_images=all_pil_images,
            tools=tools,
            config=AgentConfig(
                tenant_id=tenant_id,
                retriever_k=(
                    retrieval_config.k
                    if retrieval_config is not None
                    else 10
                ),
            ),
            checkpointer=checkpointer,
        )
        self.app = self.agent.app
        self.document_ids = document_ids
        self.tenant_id = tenant_id

    def invoke(
        self,
        inputs,
        config=None,
        tenant_id: str | None = None,
    ):
        state = dict(inputs)
        state.setdefault("tenant_id", tenant_id or self.tenant_id)
        state.setdefault("document_ids", self.document_ids)
        result = self.app.invoke(
            state,
            config=config,
        )
        if "messages" not in result:
            result["messages"] = [AIMessage(content="No answer was produced.")]
        return result
