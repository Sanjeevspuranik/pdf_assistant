import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from pdf_assistant.agent import AgentConfig, PDFAgent
from pdf_assistant.retrieval import (
    RetrievalConfig,
    RetrievedDocument,
    rerank_documents,
)


class FakeRetriever:
    def __init__(self, documents=None):
        self.documents = documents or []
        self.calls = []

    def retrieve(
        self,
        query,
        tenant_id,
        document_ids=(),
        page=None,
    ):
        self.calls.append({
            "query": query,
            "tenant_id": tenant_id,
            "document_ids": document_ids,
            "page": page,
        })
        return [
            RetrievedDocument(
                document=document,
                rank=index,
                lexical_score=1.0,
            )
            for index, document in enumerate(self.documents)
        ]


class FakeChatProvider:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content="Verified PDF answer.")

    def stream(self, messages):
        yield AIMessage(content="Verified PDF answer.")


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents
        self.filters = []

    def similarity_search(self, query, k=4, filter=None, **kwargs):
        self.filters.append(filter)
        return self.documents[:k]

    def max_marginal_relevance_search(
        self,
        query,
        k=4,
        fetch_k=12,
        lambda_mult=0.5,
        filter=None,
        **kwargs,
    ):
        self.filters.append(filter)
        return self.documents[:k]


class RetrievalAgentTests(unittest.TestCase):
    def test_chroma_retriever_applies_tenant_document_and_page_filters(self):
        from pdf_assistant.retrieval import ChromaRetriever

        documents = [
            Document(
                page_content="Page two warranty details",
                metadata={"tenant_id": "tenant-a", "document_id": "doc-a", "page": 2},
            )
        ]
        store = FakeVectorStore(documents)
        retriever = ChromaRetriever(
            store,
            RetrievalConfig(k=1, candidate_k=3),
        )

        result = retriever.retrieve(
            "warranty",
            tenant_id="tenant-a",
            document_ids=("doc-a",),
            page=2,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(store.filters[0]["$and"][0], {"tenant_id": "tenant-a"})
        self.assertIn({"document_id": "doc-a"}, store.filters[0]["$and"])
        self.assertIn({"page": 2}, store.filters[0]["$and"])

    def test_retrieval_rejects_missing_tenant(self):
        from pdf_assistant.retrieval import ChromaRetriever

        retriever = ChromaRetriever(FakeVectorStore([]))
        with self.assertRaises(ValueError):
            retriever.retrieve("question", tenant_id="")

    def test_reranking_returns_bounded_ranked_results(self):
        candidates = [
            RetrievedDocument(
                document=Document(
                    page_content="Unrelated",
                    metadata={"page": 1},
                ),
                rank=0,
                lexical_score=0.1,
            ),
            RetrievedDocument(
                document=Document(
                    page_content="Warranty coverage",
                    metadata={"page": 3},
                ),
                rank=1,
                lexical_score=0.9,
            ),
        ]

        reranked = rerank_documents("warranty coverage", candidates, k=1)

        self.assertEqual(len(reranked), 1)
        self.assertEqual(reranked[0].rank, 0)
        self.assertIn("Warranty", reranked[0].document.page_content)

    def test_graph_routes_page_question_to_page_lookup(self):
        retriever = FakeRetriever([])
        provider = FakeChatProvider()
        agent = PDFAgent(
            retriever,
            provider,
            config=AgentConfig(tenant_id="tenant-a"),
        )

        state = agent.route({
            "messages": [HumanMessage(content="Summarize page 4")],
        })

        self.assertEqual(state["intent"], "page_lookup")
        self.assertEqual(state["page"], 4)

    def test_graph_returns_insufficient_context_without_documents(self):
        retriever = FakeRetriever([])
        provider = FakeChatProvider()
        agent = PDFAgent(
            retriever,
            provider,
            config=AgentConfig(
                tenant_id="tenant-a",
                retriever_k=3,
            ),
        )

        final_state = agent.app.invoke(
            {
                "messages": [HumanMessage(content="Unknown question")],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config={"configurable": {"thread_id": "test-thread"}},
        )

        self.assertEqual(
            final_state["answer_status"],
            "insufficient_context",
        )
        self.assertIn(
            "does not contain enough context",
            final_state["messages"][-1].content,
        )
        self.assertEqual(len(provider.calls), 0)

    def test_graph_generates_with_context_and_validates_sources(self):
        context = Document(
            page_content="The warranty lasts for two years.",
            metadata={
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "file_name": "manual.pdf",
                "page": 5,
                "type": "text",
                "element_id": "element-1",
            },
        )
        retriever = FakeRetriever([context])
        provider = FakeChatProvider()
        agent = PDFAgent(
            retriever,
            provider,
            config=AgentConfig(
                tenant_id="tenant-a",
                retriever_k=1,
            ),
        )

        final_state = agent.app.invoke(
            {
                "messages": [HumanMessage(content="What is the warranty?")],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config={"configurable": {"thread_id": "answer-thread"}},
        )

        self.assertEqual(final_state["answer_status"], "answered")
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(final_state["sources"]), 1)
        self.assertEqual(final_state["sources"][0]["page"], 5)
        self.assertEqual(
            retriever.calls[0]["document_ids"],
            ("doc-a",),
        )

    def test_clarification_route_returns_followup_message(self):
        retriever = FakeRetriever([])
        provider = FakeChatProvider()
        agent = PDFAgent(
            retriever,
            provider,
        )

        final_state = agent.app.invoke(
            {
                "messages": [HumanMessage(content="")],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config={"configurable": {"thread_id": "clarification-thread"}},
        )

        self.assertEqual(
            final_state["answer_status"],
            "clarification_needed",
        )
        self.assertIn("question", final_state["messages"][-1].content.lower())

    def test_compatibility_facade_adds_tenant_and_document_scope(self):
        from pdf_assistant.compat import PDFAssistantGraph

        class VectorStore:
            pass

        facade = PDFAssistantGraph(
            VectorStore(),
            [],
            tenant_id="tenant-a",
            document_ids=("doc-a",),
            model="test-model",
            api_key="test-key",
        )

        self.assertEqual(facade.tenant_id, "tenant-a")
        self.assertEqual(facade.document_ids, ("doc-a",))

    def test_graph_checkpointer_preserves_followup_state(self):
        context = Document(
            page_content="The plan is $100 per month.",
            metadata={
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "page": 2,
                "type": "text",
            },
        )
        retriever = FakeRetriever([context])
        provider = FakeChatProvider()
        agent = PDFAgent(
            retriever,
            provider,
            config=AgentConfig(tenant_id="tenant-a"),
        )
        config = {"configurable": {"thread_id": "persistent-thread"}}

        agent.app.invoke(
            {
                "messages": [HumanMessage(content="How much is the plan?")],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config=config,
        )
        followup = agent.app.invoke(
            {
                "messages": [HumanMessage(content="Repeat that amount.")],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config=config,
        )

        self.assertGreaterEqual(len(followup["messages"]), 3)


if __name__ == "__main__":
    unittest.main()
