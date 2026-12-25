"""Public package interface for PDF Assistant UI events."""

from .config import PDFAssistantConfig
from .exceptions import (
    AuthorizationError,
    ConfigurationError,
    PDFAssistantError,
    PDFIngestionError,
    PDFValidationError,
    ProviderError,
)

__version__ = "0.1.0"

from .agent import AgentConfig, AgentState, PDFAgent
from .api import AnswerResult, IndexResult, PDFAssistant
from .compat import PDFAssistantGraph
from .embedding import (
    CachedEmbeddingProvider,
    EmbeddingCache,
    HuggingFaceEmbeddingProvider,
)
from .events import (
    AnswerCompletePayload,
    AnswerDeltaPayload,
    ClarificationRequiredPayload,
    ContextStatusPayload,
    ErrorPayload,
    ImagePreviewPayload,
    IngestionCompletePayload,
    IngestionProgressPayload,
    PagePreviewPayload,
    SourceCitation,
    SourceCitationPayload,
    TablePreviewPayload,
    UIEvent,
    UIEventPayload,
)
from .extraction import (
    ExtractedElement,
    ExtractionBatchResult,
    ExtractionFailure,
    ExtractionWarning,
)
from .ids import asset_id, chunk_id, document_id, element_id, hash_bytes
from .indexer import IncrementalIndexer, IndexingResult
from .indexing import (
    ChunkingConfig,
    DocumentChunker,
    IndexManifest,
    IndexManifestStore,
    table_to_markdown,
)
from .providers import OpenAIChatProvider
from .retrieval import (
    ChromaRetriever,
    RetrievalConfig,
    RetrievedDocument,
    lexical_score,
    rerank_documents,
)
from .tools import PageLookupResult, PDFDocumentTools
from .validation import validate_pdf
from .vectorstores import ChromaVectorRepository

__all__ = [
    "AgentConfig",
    "AgentState",
    "AnswerCompletePayload",
    "AnswerDeltaPayload",
    "AnswerResult",
    "AuthorizationError",
    "CachedEmbeddingProvider",
    "ChromaRetriever",
    "ChromaVectorRepository",
    "ChunkingConfig",
    "ClarificationRequiredPayload",
    "ConfigurationError",
    "ContextStatusPayload",
    "DocumentChunker",
    "EmbeddingCache",
    "ErrorPayload",
    "ExtractedElement",
    "ExtractionBatchResult",
    "ExtractionFailure",
    "ExtractionWarning",
    "HuggingFaceEmbeddingProvider",
    "ImagePreviewPayload",
    "IncrementalIndexer",
    "IndexManifest",
    "IndexManifestStore",
    "IndexResult",
    "IndexingResult",
    "IngestionCompletePayload",
    "IngestionProgressPayload",
    "OpenAIChatProvider",
    "PDFAgent",
    "PDFAssistant",
    "PDFAssistantConfig",
    "PDFAssistantError",
    "PDFAssistantGraph",
    "PDFDocumentTools",
    "PDFIngestionError",
    "PDFValidationError",
    "PageLookupResult",
    "PagePreviewPayload",
    "ProviderError",
    "RetrievalConfig",
    "RetrievedDocument",
    "SourceCitation",
    "SourceCitationPayload",
    "TablePreviewPayload",
    "UIEvent",
    "UIEventPayload",
    "__version__",
    "asset_id",
    "chunk_id",
    "document_id",
    "element_id",
    "hash_bytes",
    "lexical_score",
    "rerank_documents",
    "table_to_markdown",
    "validate_pdf",
]
