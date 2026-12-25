# PDF Assistant Python Package - Architecture and Scaling Design

## 1. Purpose

This document defines how to evolve the current Streamlit prototype into a reusable,
high-performance Python package with:

- Fast text, table, image, and OCR extraction
- Multimodal LangChain documents with deterministic metadata
- Incremental, deduplicated, and isolated Chroma indexing
- Provider-neutral embedding and vector-store adapters
- LangGraph-based retrieval and generation workflows
- A thin Streamlit UI that does not contain domain logic
- Stable library and CLI APIs

The design prioritizes correctness and maintainability without turning the pipeline
into an unbounded microservice architecture.

## 2. Requirements

### 2.1 Functional requirements

- Ingest local PDF paths and uploaded file streams.
- Extract text, tables, embedded images, and optional OCR text.
- Produce source-grounded answers with page and asset citations.
- Maintain separate document indexes for separate users/documents.
- Support text-only, multimodal, and LLM-free embedding modes.
- Support OpenAI and local Hugging Face/Open-source providers.
- Preserve chat and retrieval state across turns.
- Expose the same capabilities through Python APIs, CLI, and Streamlit.

### 2.2 Non-functional requirements

- Incremental processing: do not reprocess or re-embed unchanged PDFs.
- Bound memory and CPU usage with configurable concurrency.
- Stream progress for large documents.
- Fail one page or asset without losing successfully processed pages.
- Make provider latency and model cost observable.
- Use file, collection, page, and asset IDs that are stable and deterministic.
- Keep vector store writes batched and thread-safe.
- Test provider and UI behavior without external services.

## 3. Proposed package structure

```text
pdf_assistant/
  pyproject.toml
  README.md
  .env.example
  src/
    pdf_assistant/
      __init__.py
      api.py
      cli.py
      config.py
      exceptions.py
      models.py
      progress.py
      extraction/
        __init__.py
        interfaces.py
        service.py
        fitz_text.py
        pdfplumber_tables.py
        fitz_images.py
        tesseract_ocr.py
        postprocessing.py
      indexing/
        __init__.py
        interfaces.py
        service.py
        chunking.py
        langchain_adapters.py
        document_registry.py
      embedding/
        __init__.py
        interfaces.py
        huggingface.py
        openai.py
        cache.py
      vectorstores/
        __init__.py
        interfaces.py
        chroma.py
      retrieval/
        __init__.py
        interfaces.py
        service.py
        filters.py
        reranker.py
        hybrid.py
      agent/
        __init__.py
        state.py
        graph.py
        nodes/
          route.py
          retrieve.py
          rerank.py
          generate.py
          answer.py
        prompts.py
        tools.py
      providers/
        __init__.py
        interfaces.py
        openai_chat.py
        local_chat.py
      ui/
        streamlit_app.py
  tests/
    unit/
    integration/
    fixtures/
  docs/
  examples/
```

This structure separates domain contracts, provider implementations, orchestration,
and transport/UI code. It also allows a provider implementation to be replaced
without changing extraction, indexing, retrieval, or LangGraph logic.

## 4. Core package API

```python
from pdf_assistant import PDFAssistant

assistant = PDFAssistant.open(
    "manual.pdf",
    config=AssistantConfig(),
)

answer = await assistant.ask("What is the warranty period?")

print(answer.text)
for source in answer.sources:
    print(source.page, source.quote)
```

The package should expose synchronous and asynchronous APIs rather than building
all behavior directly into Streamlit callbacks:

```python
PDFAssistant.open(...)
PDFAssistant.index(...)
PDFAssistant.ask(...)
PDFAssistant.astream(...)
PDFAssistant.get_page(...)
PDFAssistant.close(...)
```

## 5. Domain and document data contracts

### 5.1 Extraction result

Use immutable data classes or Pydantic models for extraction output:

```python
@dataclass(frozen=True, slots=True)
class ExtractedElement:
    document_id: str
    page: int
    element_type: str
    content: str | None
    image_path: str | None
    bbox: tuple[float, float, float, float] | None
    position: int
    model: str | None
```

Assets should be stored separately instead of keeping PIL objects inside
`LangChain Document` values. The document metadata should contain only searchable
and filtering fields plus stable asset references.

### 5.2 LangChain document contract

All vector-store documents should be LangChain `Document` instances with a
stable shape:

```python
Document(
    id="sha256-content-and-location",
    page_content="...",
    metadata={
        "document_id": "...",
        "document_hash": "sha256...",
        "file_name": "manual.pdf",
        "page": 12,
        "element_type": "text",
        "section": "Operating Instructions",
        "chunk_index": 4,
        "parent_id": "page-12",
        "bbox": [1, 2, 3, 4],
        "asset_id": "image-12-3",
        "source": "text",
    },
)
```

Page metadata is one-based, as required by citations. Empty, whitespace-only,
and duplicate content must not create chunks.

### 5.3 Stable IDs

Use deterministic IDs for deduplication:

```text
document_id = sha256(normalized file bytes)
element_id  = sha256(document_id + page + element_type + normalized content)
chunk_id    = sha256(element_id + chunk_index)
asset_id    = sha256(document_id + page + asset ordinal)
```

This permits incremental upserts and prevents the same PDF from creating duplicate
vectors after reprocessing.

## 6. Extraction design

### 6.1 Pattern: Strategy plus backend registry

Use a `PageExtractor` protocol with independent implementations:

- `FitzTextExtractor`
- `PdfPlumberTableExtractor`
- `FitzImageExtractor`
- `TesseractOcrExtractor`

The Strategy pattern is appropriate because each page asset needs different parsing
logic and OCR is optional. Callers select the strategies rather than embedding
backend-specific branches in the pipeline.

A backend registry and factory select implementations from configuration. Registry
selection is useful when support grows beyond three backends; it avoids a large
factory `if`/`elif` chain.

### 6.2 Pattern: Pipeline/Template orchestration

`ExtractionService` coordinates the phases:

1. Open and validate the PDF.
2. Detect document and per-page characteristics.
3. Schedule text/table/image/OCR jobs.
4. Merge page output in page and position order.
5. Run postprocessing and deduplication.
6. Persist extracted assets and emit progress.

The orchestrator owns process order, while strategies own backend-specific work.
This is a Template Method/Pipeline combination: the overall lifecycle is stable,
but page capabilities and providers remain replaceable.

### 6.3 Fast page scheduling

Use bounded concurrency rather than one thread per page:

```python
CPU/page pool: min(os.cpu_count(), configured_workers)
I/O/table pool: max(2, configured_workers // 2)
```

For each page:

- Open one PyMuPDF document handle per worker.
- Run text extraction in PyMuPDF.
- Run pdfplumber table extraction independently.
- Extract only embedded images above the configured threshold.
- Defer OCR until text density indicates a scanned page.
- Use process workers only for expensive CPU or OCR operations.
- Keep BLIP/transformer captioning in a shared model process or preloaded pool,
  rather than creating a model for each file or page.

PyMuPDF is the high-throughput default text and image backend. pdfplumber remains
the table backend because it exposes useful table geometry and extraction behavior.
OCR is a fallback Strategy, not a default pass.

### 6.4 Memory and I/O

- Stream pages instead of extracting every page into a long-lived list.
- Use file-backed temporary storage for extracted assets.
- Copy page images only after a size and deduplication check.
- Reuse PIL buffers between batch jobs.
- Limit in-memory extraction batches based on bytes or element count.
- Close document handles deterministically.
- Never place the full PDF, every page image, and every table in one object graph.

### 6.5 Resilient page failures

Use a result model that distinguishes success, skipped, and failed assets:

```python
ExtractionBatchResult(
    elements=[...],
    warnings=[...],
    failures=[...],
)
```

Do not catch broad exceptions without recording the exception type and page.
OCR or image failure must not remove text extraction from the document.

## 7. Embedding and chunking design

### 7.1 Pattern: Adapter

Embedding implementations adapt provider APIs to one internal protocol:

```python
class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
```

Use this protocol for Hugging Face and OpenAI adapters. It prevents provider
details from leaking into chunking or vector-store code.

### 7.2 Batch embedding

The `EmbeddingService` should:

- Normalize whitespace.
- Remove exact duplicate text.
- Batch texts by provider token and item limits.
- Preserve input positions.
- Use bounded retries with exponential backoff.
- Cache embeddings by exact document hash, content hash, and model name.
- Parallelize provider calls only within provider limits.

Exact text caching is safe and low-cost. Cache keys must include:

```text
embedding_model_name
embedding_model_revision
normalization_version
text_hash
```

This prevents stale vectors after model or preprocessing changes.

### 7.3 Chunking policy

Use content-aware splitting:

- Text: recursive character splitting with sentence/header boundaries.
- Table: retain a complete table or one complete logical row group.
- Image: caption plus short context; keep position metadata.
- OCR: mark `element_type="ocr"` and preserve the original page text separately.

Recommended defaults:

```text
Text chunk size: 1000 characters
Text overlap: 100 characters
Maximum row or table height: provider chunk limit
Image caption: 40-80 tokens
```

These are starting values. Configuration and evaluation should determine final
sizes rather than hard-coded constants.

### 7.4 Parent-child retrieval

Store two levels:

- Child chunks: small, precise retrieval units.
- Parent content: page or section documents used for generation.

The vector store indexes child documents. The retrieval service maps child
`parent_id` values to parent documents. This combines precise retrieval with
complete context and avoids oversized vectors.

## 8. Chroma and vector-store design

### 8.1 Pattern: Repository plus adapter

`VectorRepository` owns collection lifecycle and methods such as:

```python
upsert(document_hash, documents)
delete(document_hash)
search(query_embedding, filters, k)
get(document_hash)
```

`ChromaVectorStore` adapts the repository contract to Chroma. A future PostgreSQL
or Qdrant implementation can satisfy the same contract.

### 8.2 Collection isolation

Use one Chroma collection per logical user or application tenant, and separate
document filtering inside the collection:

```text
Collection: pdf-assistant-{tenant_hash}
Filter: document_id == document_hash
```

Do not replace a collection for every upload. Each vector must contain
`document_id` and `tenant_id` in metadata, and all retrieval calls must apply
those filters.

For local single-user use, a collection per document is simpler but creates
collection churn. A tenant collection with strict metadata filtering is more
scalable and supports cross-document search.

### 8.3 Fast creation and incremental indexing

`IndexingService` should:

1. Compute and register the document hash.
2. Check an index manifest for unchanged and changed chunks.
3. Normalize, split, and deduplicate chunks.
4. Embed new or changed chunks in batches.
5. Upsert in batches.
6. Delete chunks missing from the current document.
7. Atomically update the index manifest.

Use Chroma `add` only for new IDs and `upsert` only for changed IDs. The manifest
should prevent a successful vector write from being followed by stale metadata
state.

Recommended operations:

```text
Batch size: 64-256 documents
Collection persist interval: 64-256 writes or one completed document
Embeddings: one shared batched call per prepared chunk batch
Writes: one upsert per batch
Rebuild: explicit manifest mismatch or model change
```

These values must be benchmarked. Batch size is hardware and provider dependent.

### 8.4 Chroma tuning

Tune:

- HNSW `M`
- Construction and search parameters
- Number of retrieved candidates
- Collection size and segment count
- Persistence interval
- Metadata filtering cardinality

Do not tune search values until baseline recall and latency measurements exist.
The first optimization is usually removing repeated writes and embeddings, not
changing HNSW parameters.

## 9. Retrieval design

### 9.1 Retriever strategy

The default retriever combines:

- Dense Chroma similarity search
- BM25 keyword search for exact terms and identifiers
- Metadata filtering
- Reciprocal-rank fusion or weighted score fusion
- Optional cross-encoder reranking

BM25 and reranking must be optional. Dense-only retrieval is the fastest baseline,
and reranking is only enabled when the query or corpus merits the extra latency.

### 9.2 Filters and scope

Every query must apply:

```text
tenant_id
document_id or document allow-list
optional element type
optional page range
```

This prevents cross-user, cross-document, and page-context leakage. Retrieval
should be logged with metadata IDs, not raw document content.

### 9.3 Confidence and fallback

The answer flow should return a structured result even when context is weak:

```python
class AnswerResult:
    text: str
    sources: list[SourceCitation]
    confidence: float
    status: Literal["answered", "insufficient_context", "clarification_needed"]
```

If a context threshold is not met, the LLM should not produce a confident answer.
The UI and API can then show a clarification or missing-context response.

## 10. LangGraph architecture

### 10.1 State

Use typed state rather than untyped dictionaries:

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    document_ids: list[str]
    intent: str
    retrieval_query: str
    context: list[RetrievedDocument]
    sources: list[SourceCitation]
    answer_status: str
```

Use the LangGraph `add_messages` reducer for chat state where history is stored.
The package should not use a fixed `thread_id="1"` for every session.

### 10.2 Node graph

```mermaid
flowchart TD
    START --> Route
    Route -->|document question| Retrieve
    Route -->|page request| PageLookup
    Route -->|clarification| Clarify
    Retrieve --> Filter
    Filter --> Rerank
    Rerank -->|sufficient context| Generate
    Rerank -->|no context| Fallback
    PageLookup --> Generate
    Generate --> ValidateCitations
    ValidateCitations --> END
    Fallback --> END
```

Separate nodes should perform one task:

- `route`: classify an intent and retrieve explicit document/page constraints.
- `retrieve`: fetch candidate documents.
- `rerank`: score candidates and choose source limits.
- `page_lookup`: implement direct page tools.
- `generate`: call the selected chat provider.
- `validate_citations`: confirm citations exist and are supported by context.
- `fallback`: ask for clarification or report insufficient context.

Node outputs should be serializable and testable. External provider calls belong
at graph boundaries, not inside pure state transformations.

### 10.3 Subgraphs

Use subgraphs for stable domain capabilities:

- PDF ingestion subgraph
- Retrieval subgraph
- Answer validation subgraph

The top-level graph does not need to know the inner index or retrieval details.
Subgraphs give each capability an independently testable state and restart point.

### 10.4 State persistence

Use a LangGraph checkpointer for server deployments. Thread IDs must be derived
from authenticated session or conversation IDs, never a constant.

Persistence policy:

- Do not store raw API keys or unencrypted document content in graph state.
- Store chat messages and document references.
- Bound message history with a summarization or sliding-window policy.
- Invalidate chat state when the active document set changes.
- Version graph and state schemas for upgrade compatibility.

### 10.5 Provider abstraction

Use a chat provider protocol and retry/circuit-breaker decorator:

```python
class ChatProvider(Protocol):
    def generate(self, messages: list[BaseMessage], **options) -> AIMessage: ...
```

LangGraph nodes depend on this protocol, not `ChatOpenAI` directly. This makes
OpenAI, Azure OpenAI, Ollama, or another provider a configuration choice.

Streaming, timeout, retry, and token-limit behavior should be implemented at
provider or service boundaries.

### 10.6 Tools

Use tools for deterministic operations:

- `get_page_text(document_id, page)`
- `get_page_image(document_id, page, asset_id)`
- `get_table(document_id, table_id)`
- `search_with_filters(...)`

Tools do not introduce an arbitrary Python `eval` or unrestricted filesystem
access. Tool arguments and document scopes must be validated.

## 11. Concurrency and performance model

### 11.1 Ingestion

The ingestion service should return a job handle and support:

- Progress callbacks
- Asynchronous execution
- Cancellation
- Retry of failed stages
- Partial results

CPU, I/O, embedding, and remote-provider stages should have separate bounded
concurrency controls. One global thread pool must not be reused for every stage.

### 11.2 Caching

Cache:

- Document validation and extraction manifests
- Embedding vectors
- Model instances
- Page text
- Table normalization
- BLIP captions
- Retrieval results for repeated identical queries

Use TTLs for retrieval caches and invalidate document caches after reindexing.
Model caches should be process-local; embedding caches may be disk-backed.

### 11.3 Streaming

Stream model tokens through the API and Streamlit. UI rendering should not wait
for extraction or indexing to finish.

For large PDFs, ingestion should:

- Show extraction/indexing stage progress
- Stream per-page or per-batch completion
- Be cancellable
- Avoid rebuilding the entire session state

### 11.4 Backpressure

In a web deployment, an ingestion or embedding queue should:

- Limit concurrent jobs per tenant
- Set maximum PDF size and page count
- Set maximum batch and queue sizes
- Reject duplicate active jobs
- Enqueue work rather than blocking request threads

A queue may be unnecessary for a local package demo. It should be a deployment
adapter, not a required core dependency.

## 12. Configuration

Use Pydantic settings with environment-variable and explicit-config precedence:

```text
explicit arguments
environment variables
defaults
```

Configuration groups:

```text
ExtractionConfig
ChunkingConfig
EmbeddingConfig
VectorStoreConfig
RetrieverConfig
ChatConfig
ServerConfig
ObservabilityConfig
```

API keys must remain secret configuration, never domain models or indexed
metadata.

## 13. Observability

Log structured events for:

- PDF validation and document hash
- Extraction page and stage duration
- Extraction warning/failure counts
- Chunk and batch counts
- Embedding cache hits/misses
- Chroma add/upsert/delete counts
- Retrieval candidate, rerank, and source counts
- LLM token usage, latency, and status
- Citation validation status

Use trace IDs across ingestion and answer requests. Never log raw file content,
full prompts, or credentials by default.

Metrics should distinguish:

- CPU extraction
- OCR
- Embedding
- Vector writes
- Retrieval
- Reranking
- LLM generation

## 14. Security and data isolation

- Validate extension, MIME type, size, PDF structure, and page limits.
- Do not execute embedded PDF JavaScript or external resources.
- Sanitize rendered filenames and temporary paths.
- Use `document_id`, `tenant_id`, and collection scope as mandatory filters.
- Add a no-cross-tenant helper to every vector and asset lookup.
- Store API keys only in environment variables or a secret provider.
- Delete temporary files and assets with an explicit lifecycle.
- Redact secrets and document text from debug output.

## 15. Public package extensions

Add optional extra dependencies:

```text
pdf-assistant[text]
pdf-assistant[ocr]
pdf-assistant[vision]
pdf-assistant[openai]
pdf-assistant[streamlit]
pdf-assistant[all]
```

Core package imports must not require all optional providers. Provider imports
should occur only when the provider is selected.

## 16. Testing and quality gates

### 16.1 Unit tests

- PDF validation
- Stable document and chunk ID generation
- Text/table/image extraction adapter behavior
- OCR fallback decisions
- Chunk boundary behavior
- Embedding batching and cache keys
- Chroma repository argument and filter construction
- Retrieval fusion
- Graph node transitions
- Citation validation

### 16.2 Integration tests

- Real PDF extraction fixtures
- Chroma in a temporary directory
- Incremental re-index with an unchanged PDF
- Changed PDF re-index
- Deleted chunk cleanup
- Same document from two tenants
- Fake chat provider and retriever
- LangGraph streamed answer
- Streamlit smoke test

### 16.3 Quality evaluations

Maintain an evaluation corpus with questions, page references, expected answers,
and document-specific images/tables.

Metrics:

```text
retrieval recall@k
retrieval precision@k
page hit rate
answer faithfulness
citation precision
unsupported claim rate
index latency
query latency
GPU/CPU memory
embedding cost
LLM cost
```

Retrieval and answer evaluations must run against fixed model and corpus
versions. A model upgrade should not be accepted without recall and faithfulness
regression measurements.

## 17. Performance benchmarks

Define a benchmark suite for:

- Pages per second
- PDF size versus extraction time
- Text versus scanned PDFs
- Table-heavy PDFs
- Image-heavy PDFs
- Embedding throughput
- Chroma add/upsert throughput
- Query retrieval latency
- Reranking latency
- End-to-end answer latency
- Peak memory

Store benchmark environment details:

```text
Python version
OS and CPU
GPU and VRAM
PyMuPDF/pdfplumber/transformer versions
embedding model revision
PDF corpus characteristics
```

Performance work should be accepted only if the relevant benchmark improves
without regression in extraction, recall, answer faithfulness, or memory bounds.

## 18. Migration plan

### Phase 1: Contracts and package boundaries

- Create `src/pdf_assistant/`.
- Move extraction, indexing, retrieval, and agent code behind interfaces.
- Add Pydantic configuration and immutable result models.
- Add unit tests and temporary fixture PDFs.

### Phase 2: Extraction and indexing

- Replace broad exception handling with result objects and logging.
- Implement stable document and chunk IDs.
- Add document manifests and incremental upsert.
- Add tenant/document filters.
- Add batched embedding and cache support.

### Phase 3: Agent workflow

- Replace fixed graph state and constant thread IDs.
- Add routing, retrieval, reranking, fallback, and citation validation nodes.
- Add LangGraph checkpointer support.
- Introduce provider protocol and tests with a fake provider.

### Phase 4: Product and deployment

- Convert Streamlit to a view over the public package API.
- Add source citations and relevant asset views.
- Add CLI commands.
- Add background ingestion for web deployments.
- Add CI, linting, type checking, test coverage, and package build checks.

### Phase 5: Scale and optimization

- Add hybrid retrieval and reranking after baseline measurements.
- Add OCR and vision provider support.
- Add queue-backed ingestion if concurrent web requests require it.
- Add tenant isolation and persistence to vector/retrieval infrastructure.
- Measure and tune HNSW parameters.

## 19. Key architecture decisions

| Decision | Chosen pattern | Reason |
|---|---|---|
| PDF backends | Strategy + Registry | Extraction tools differ; selection should be configuration-driven |
| Ingestion stages | Pipeline/Template | The lifecycle is stable; individual stages are replaceable |
| Embeddings | Adapter + Protocol | Providers vary in API, batching, and limits |
| Vector store | Repository + Adapter | Domain code should not depend on Chroma classes |
| Chunk documents | LangChain `Document` contract | Preserves LangChain/LangGraph ecosystem compatibility |
| Agent | Typed LangGraph state machine | Retrieval and generation become observable and testable |
| Text, table, image extraction | Separate strategies | Prevents one format-specific implementation from slowing or blocking another |
| Multi-document isolation | Tenant collection + document metadata | More scalable than one collection per answer or per session |
| PDF asset storage | File-backed asset repository | Avoids retaining large PIL objects in vector documents |
| Chat persistence | LangGraph checkpointer | Provides real conversation continuity for deployment |
| UI | Thin Streamlit adapter | Domain behavior remains reusable outside Streamlit |
| Process concurrency | Bounded stage-specific pools | Avoids oversubscription and uncontrolled memory growth |

## 20. Non-goals

The first release should not introduce:

- A distributed microservice for every package module
- Kubernetes or a queue as an initial mandatory dependency
- Multiple vector databases behind the core API
- A general-purpose PDF engine or OCR service
- Arbitrary agent tool execution
- A custom vector index before Chroma baselines are measured
- Complex parent-child retrieval before it is measured against quality needs

These boundaries keep the package understandable and prevent infrastructure
complexity from outweighing PDF and retrieval quality.

## 21. Windows API CLI and application bootstrap

The repository should provide two Windows entry points for local setup and use:

- `setup.bat`: creates an isolated environment and installs all application packages.
- `start.bat`: validates the environment and starts the Streamlit application.

### 21.1 `setup.bat` responsibilities

`setup.bat` is the only bootstrap script that should modify the Python environment.
It should:

1. Change to the repository directory.
2. Detect `py` or `python`.
3. Create `.venv` with Python 3.10 or newer.
4. Activate `.venv`.
5. Upgrade `pip`, `setuptools`, and `wheel`.
6. Install the application and provider dependencies.
7. Create `.env` when it does not exist.
8. Prompt for `OPENAI_API_KEY` when no key is configured.
9. Default `OPENAI_MODEL` to `gpt-4o-mini` only when it is absent.
10. Print the environment and launch instructions.

Core package dependencies are installed explicitly in the prototype:

```text
streamlit
langchain-core
langchain-community
langchain-openai
langchain-huggingface
langchain-text-splitters
langgraph
pymupdf
pdfplumber
torch
transformers
pillow
chromadb
sentence-transformers
python-dotenv
```

As the package migrates to `pyproject.toml`, `setup.bat` should install from the
project manifest instead of maintaining a second dependency list. The intended
command is:

```bat
python -m pip install -e ".[streamlit,openai,vision]"
```

The batch scripts should remain thin bootstrap adapters. Package dependency
resolution, package metadata, optional extras, and lock files belong in
`pyproject.toml`; they do not belong in batch logic.

### 21.2 `start.bat` responsibilities

`start.bat` should:

1. Change to the repository directory.
2. Run `setup.bat` when `.venv` is missing.
3. Activate `.venv`.
4. Import required runtime modules as a fast environment check.
5. Warn if `.env` is missing.
6. Start Streamlit with `python -m streamlit run app.py`.
7. Forward optional Streamlit arguments unchanged.

The application should accept the future CLI/API mode through the package entry
point rather than calling provider logic directly from batch files:

```bat
python -m pdf_assistant.cli index manual.pdf
python -m pdf_assistant.cli ask "What is the warranty period?"
python -m pdf_assistant.cli serve
```

In the current prototype, `python -m streamlit run app.py` is the transport
entry point. The package migration should move this to a project CLI or
console-script entry point.

### 21.3 API CLI configuration and secrets

Configuration should follow this precedence:

```text
explicit CLI arguments
environment variables
.env file
Pydantic settings defaults
```

At minimum, `.env.example` should document:

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
PDF_ASSISTANT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
PDF_ASSISTANT_CHROMA_PATH=.chroma
PDF_ASSISTANT_MAX_PDF_MB=50
PDF_ASSISTANT_WORKERS=4
```

Secrets must not be written to source control or logs. `.env` must remain in
`.gitignore`, and setup output must not print or store the entered API key
outside the `.env` file.

Before future interactive password or secret entry, the CLI should prefer:

- Environment variables
- OS secret stores
- Pydantic settings
- A masked terminal prompt as a final fallback

This keeps automated setup and CI usable without a prompt while preventing
key duplication across shell history or application state.

## 22. Project-specific UI events

PDF Assistant should use typed, project-specific UI events rather than a generic
layout engine or model-generated HTML. The event contract describes PDF
application actions while the Streamlit adapter decides how to present them.

An event is a small, validated, serializable instruction. It must not contain
Python objects, executable code, arbitrary HTML, CSS, or UI library internals.
This keeps answers safe and makes the same events usable by Streamlit, CLI, API,
and a future alternate frontend.

### 22.1 Event envelope

```python
class UIEvent(BaseModel):
    event_id: str
    event_type: Literal[
        "answer_delta",
        "answer_complete",
        "source_citation",
        "page_preview",
        "table_preview",
        "image_preview",
        "context_status",
        "clarification_required",
        "ingestion_progress",
        "ingestion_complete",
        "error",
    ]
    conversation_id: str
    document_ids: tuple[str, ...] = ()
    payload: UIEventPayload
```

UI events should use stable event IDs, monotonic sequence numbers, and terminal
event types. A sequence number allows the Streamlit adapter to ignore duplicates
after reconnect or re-render.

The payload should be one of the project-specific payload classes below. Pydantic
discriminated unions should validate event construction and reject unknown
event types.

### 22.2 Answer events

```python
class AnswerDeltaPayload(BaseModel):
    delta: str


class AnswerCompletePayload(BaseModel):
    status: Literal["answered", "insufficient_context", "clarification_needed"]
    confidence: float
    answer_id: str
```

The generation node may emit `answer_delta` events while the chat provider
streams tokens. `answer_complete` is emitted once and marks the answer as final.
Only the package API should append partial text to conversation state; the UI
adapter should not mutate domain state.

### 22.3 Citation and source events

```python
class SourceCitation(BaseModel):
    document_id: str
    file_name: str
    page: int
    element_type: Literal["text", "table", "image", "ocr"]
    element_id: str
    quote: str | None = None
    asset_id: str | None = None
    section: str | None = None
    bbox: tuple[float, float, float, float] | None = None


class SourceCitationPayload(BaseModel):
    sources: tuple[SourceCitation, ...]
    selected_source_id: str | None = None
```

The `source_citation` event is emitted after citation validation succeeds.
Citations must refer to indexed document IDs and validated page/asset IDs.
The adapter must apply tenant/document authorization before loading previews.

The UI may render:

- A compact source list
- Page-number chips
- Document and page navigation
- A highlighted quote or bounding box
- Related image/table previews

### 22.4 Document preview events

```python
class PagePreviewPayload(BaseModel):
    document_id: str
    page: int
    highlight: tuple[float, float, float, float] | None = None


class TablePreviewPayload(BaseModel):
    document_id: str
    page: int
    table_id: str
    title: str | None = None


class ImagePreviewPayload(BaseModel):
    document_id: str
    page: int
    asset_id: str
    caption: str | None = None
```

Project-specific preview events are preferable to embedding a PIL image or table
object in chat state. The event identifies authorized, retrievable artifacts,
which lets each transport enforce size, caching, and display policies.

The Streamlit renderer should:

- Load the page or asset through the PDF Assistant asset repository
- Render a bounded preview
- Display the source page and document name
- Provide a direct “open or download page” action
- Never trust event paths as filesystem paths

### 22.5 Retrieval and clarification events

```python
class ContextStatusPayload(BaseModel):
    document_count: int
    source_count: int
    insufficient_context: bool
    confidence: float | None = None


class ClarificationRequiredPayload(BaseModel):
    question: str
    suggested_actions: tuple[str, ...] = ()
```

`context_status` is optional and may be collapsed behind a debug or details view.
The event communicates whether the retriever found enough authorized context;
it must not expose raw chunks or embedding scores in the normal UI.

`clarification_required` is emitted when the graph cannot answer safely. It
should provide a short human-readable question and allowed follow-up actions,
not a free-form UI layout.

### 22.6 Ingestion events

```python
class IngestionProgressPayload(BaseModel):
    document_id: str | None = None
    file_name: str
    stage: Literal["validating", "extracting", "captioning", "chunking",
                   "embedding", "indexing"]
    completed: int
    total: int
    status_message: str | None = None


class IngestionCompletePayload(BaseModel):
    document_id: str
    file_name: str
    page_count: int
    text_count: int
    table_count: int
    image_count: int
    ocr_count: int
    elapsed_seconds: float
```

Ingestion is emitted at coarse stages and bounded page/batch intervals. The
progress callback should not emit for every single chunk or model token. The
adapter should update an existing progress object instead of creating repeated
Streamlit containers.

### 22.7 Error events

```python
class ErrorPayload(BaseModel):
    code: Literal[
        "invalid_pdf",
        "pdf_too_large",
        "page_limit",
        "provider_unavailable",
        "missing_api_key",
        "ingestion_failed",
        "retrieval_failed",
        "generation_failed",
        "unauthorized_document",
        "unexpected",
    ]
    message: str
    retryable: bool
    retry_action: str | None = None
```

Error events must contain actionable text, but no provider secrets, raw
exception payloads, filesystem paths, or tenant/document content. Broad
unexpected exceptions may be recorded in server logs with a trace ID and
reported through a generic public message.

### 22.8 Stream emission

The LangGraph answer, ingestion, and retrieval services should expose an async
event stream:

```python
async for event in assistant.astream_events(
    question,
    conversation_id=session_id,
    document_ids=active_document_ids,
):
    await event_sink.emit(event)
```

The event sink protocol is the UI boundary:

```python
class UIEventSink(Protocol):
    async def emit(self, event: UIEvent) -> None: ...
```

For Streamlit, a sink appends events to session state and rerenders only the
affected answer/source container. For a CLI, it maps events to text and
progress output. For an HTTP API, it maps events to Server-Sent Events or JSON
stream frames.

LangGraph nodes and the public Python API must not import `streamlit`.

### 22.9 Streamlit rendering policy

The project-specific renderer belongs under `pdf_assistant/ui/`:

```text
pdf_assistant/ui/
  streamlit_app.py
  streamlit_sink.py
  renderers/
    answer.py
    citations.py
    page_preview.py
    table_preview.py
    image_preview.py
    ingestion.py
    errors.py
```

Each renderer should handle one event family. An unknown or unsupported event
must be logged and ignored or fail validation; it must not evaluate untrusted
payload content or change package state.

The UI should preserve:

- Streaming answer layout without large page reflows
- Citation and preview state across reruns
- Active document and conversation IDs
- Partial answers after a transport interruption
- Cancelable ingestion and answer requests
- Bounded image and table previews
- Loading, empty, failure, and insufficient-context states

### 22.10 Event and state versioning

Event models should have a `schema_version` or package major-version namespace.
The public API and Streamlit adapter should reject incompatible event schemas
instead of silently dropping fields.

Event payloads should be separate from persisted chat state. Chat persistence
stores the final answer and citation IDs, while a UI rerun reconstructs
previews and source cards from authorized repositories.

### 22.11 Scope boundary

The project-specific event module should contain only PDF Assistant concepts:

- Answers
- Citations
- Pages
- Tables
- Images
- OCR
- PDFs
- Ingestion
- Retrieval context

A generic layout or component package should not be introduced until a second
project demonstrates the need for it. Until then, typed event classes and
streamlit renderer functions remain internal project capabilities.
