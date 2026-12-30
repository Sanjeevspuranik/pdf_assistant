import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image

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
        self.assertEqual(store.filters[0], {"page": 2})

    def test_retriever_rejects_wrong_tenant_and_document(self):
        from pdf_assistant.retrieval import ChromaRetriever

        documents = [
            Document(
                page_content="Wrong tenant",
                metadata={
                    "tenant_id": "tenant-b",
                    "document_id": "doc-a",
                    "page": 2,
                },
            ),
            Document(
                page_content="Wrong document",
                metadata={
                    "tenant_id": "tenant-a",
                    "document_id": "doc-b",
                    "page": 2,
                },
            ),
        ]
        retriever = ChromaRetriever(
            FakeVectorStore(documents),
            RetrievalConfig(k=5, candidate_k=5),
        )

        result = retriever.retrieve(
            "wrong",
            tenant_id="tenant-a",
            document_ids=("doc-a",),
        )

        self.assertEqual(result, [])

    def test_retrieval_rejects_missing_tenant(self):
        from pdf_assistant.retrieval import ChromaRetriever

        retriever = ChromaRetriever(FakeVectorStore([]))
        with self.assertRaises(ValueError):
            retriever.retrieve("question", tenant_id="")

    def test_reranking_preserves_retrieval_order_and_bound(self):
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
        self.assertIn("Unrelated", reranked[0].document.page_content)

    def test_followup_question_reuses_previous_topic(self):
        agent = PDFAgent(
            FakeRetriever([]),
            FakeChatProvider(),
            config=AgentConfig(tenant_id="tenant-a"),
        )
        state = {
            "messages": [
                HumanMessage(content="What is PCA?"),
                AIMessage(content="PCA reduces dimensionality."),
                HumanMessage(content="Explain it with an example."),
            ]
        }

        query = agent._followup_retrieval_query(
            state,
            "Explain it with an example.",
        )

        self.assertIn("What is PCA?", query)
        self.assertIn("Explain it with an example.", query)

    def test_pca_followup_adds_retrieval_terms(self):
        agent = PDFAgent(
            FakeRetriever([]),
            FakeChatProvider(),
            config=AgentConfig(tenant_id="tenant-a"),
        )
        state = {
            "messages": [
                HumanMessage(
                    content="How does eigen-decomposition relate to PCA?"
                ),
                AIMessage(content="It is part of PCA."),
                HumanMessage(content="Explain it with an example."),
            ]
        }

        query = agent._followup_retrieval_query(
            state,
            "Explain it with an example.",
        )

        self.assertIn("PCA", query)
        self.assertIn("covariance", query)
        self.assertIn("dimensionality reduction", query)

    def test_graph_routes_greeting_to_clarification(self):
        agent = PDFAgent(
            FakeRetriever([]),
            FakeChatProvider(),
            config=AgentConfig(tenant_id="tenant-a"),
        )

        state = agent.route({
            "messages": [HumanMessage(content="hi")],
        })

        self.assertEqual(state["intent"], "clarification")
        self.assertIn("Hello", state["clarification"])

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

    def test_generate_marks_explicit_insufficient_response(self):
        class InsufficientChatProvider:
            def invoke(self, messages):
                return AIMessage(
                    content=(
                        "The provided context does not mention eigenvalues "
                        "or eigenvectors."
                    )
                )

            def stream(self, messages):
                yield AIMessage(content="Insufficient context")

        context = Document(
            page_content="Linear algebra basics.",
            metadata={
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "page": 34,
                "type": "text",
            },
        )
        agent = PDFAgent(
            FakeRetriever([context]),
            InsufficientChatProvider(),
            config=AgentConfig(
                tenant_id="tenant-a",
                retriever_k=1,
            ),
        )

        final_state = agent.app.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="How eigenvalues and eigenvectors are used?"
                    )
                ],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config={"configurable": {"thread_id": "insufficient-thread"}},
        )

        self.assertEqual(
            final_state["answer_status"],
            "insufficient_context",
        )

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

    def test_generate_accepts_partial_but_specific_response(self):
        class PartialChatProvider:
            def invoke(self, messages):
                return AIMessage(
                    content=(
                        "The provided context does not specifically address "
                        "the full importance, but it mentions PCA."
                    )
                )

            def stream(self, messages):
                yield AIMessage(content="Partial response")

        context = Document(
            page_content="PCA uses eigenvectors.",
            metadata={
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "page": 42,
                "type": "text",
            },
        )
        agent = PDFAgent(
            FakeRetriever([context]),
            PartialChatProvider(),
            config=AgentConfig(
                tenant_id="tenant-a",
                retriever_k=1,
            ),
        )

        final_state = agent.app.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="How are eigenvectors important?"
                    )
                ],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config={"configurable": {"thread_id": "partial-thread"}},
        )

        self.assertEqual(final_state["answer_status"], "answered")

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

    def test_checkpoint_state_does_not_serialize_pil_images(self):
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
            all_pil_images=[{
                "page": 2,
                "index": 0,
                "image": Image.new("RGB", (16, 16), "white"),
            }],
            config=AgentConfig(tenant_id="tenant-a"),
        )

        final_state = agent.app.invoke(
            {
                "messages": [HumanMessage(content="How much is the plan?")],
                "tenant_id": "tenant-a",
                "document_ids": ("doc-a",),
            },
            config={"configurable": {"thread_id": "pil-safe-thread"}},
        )

        self.assertEqual(len(final_state["relevant_images"]), 1)
        relevant_image = final_state["relevant_images"][0]
        self.assertNotIn("image", relevant_image)
        self.assertEqual(relevant_image["page"], 2)
        self.assertEqual(relevant_image["asset_id"], "doc-a:2:0")


if __name__ == "__main__":
    unittest.main()
