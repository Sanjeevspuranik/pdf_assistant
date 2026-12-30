"""Configuration and environment handling for PDF Assistant."""

from collections.abc import Mapping
from pathlib import Path
from typing import Self

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class PDFAssistantConfig(BaseModel):
    """Validated configuration for local PDF Assistant processes."""

    model_config = ConfigDict(extra="forbid")

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: Path = Path(".chroma")
    max_pdf_mb: int = Field(default=50, ge=1, le=500)
    workers: int = Field(default=4, ge=1, le=64)
    max_pages: int = Field(default=500, ge=1, le=10000)
    provider_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=600.0,
    )
    provider_retries: int = Field(default=2, ge=0, le=10)
    log_level: str = "INFO"
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    embedding_batch_size: int = Field(default=64, ge=1, le=1024)
    retrieval_k: int = Field(default=10, ge=1, le=50)
    retrieval_candidate_k: int = Field(default=30, ge=1, le=200)
    retrieval_use_mmr: bool = False
    retrieval_mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)
    retrieval_confidence_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> Self:
        load_dotenv()
        import os

        source = environ if environ is not None else os.environ
        api_key = source.get("OPENAI_API_KEY")

        def read_int(name: str, default: str) -> int:
            value = source.get(name, default)
            try:
                return int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer") from exc

        def read_float(name: str, default: str) -> float:
            value = source.get(name, default)
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a number") from exc

        use_mmr = source.get(
            "PDF_ASSISTANT_RETRIEVAL_USE_MMR",
            "false",
        ).strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            openai_api_key=SecretStr(api_key) if api_key else None,
            openai_model=source.get("OPENAI_MODEL", "gpt-4o-mini"),
            embedding_model=source.get(
                "PDF_ASSISTANT_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            chroma_path=Path(
                source.get("PDF_ASSISTANT_CHROMA_PATH", ".chroma")
            ),
            max_pdf_mb=read_int("PDF_ASSISTANT_MAX_PDF_MB", "50"),
            workers=read_int("PDF_ASSISTANT_WORKERS", "4"),
            max_pages=read_int("PDF_ASSISTANT_MAX_PAGES", "500"),
            provider_timeout_seconds=read_float(
                "PDF_ASSISTANT_PROVIDER_TIMEOUT_SECONDS",
                "60",
            ),
            provider_retries=read_int(
                "PDF_ASSISTANT_PROVIDER_RETRIES",
                "2",
            ),
            log_level=source.get(
                "PDF_ASSISTANT_LOG_LEVEL",
                "INFO",
            ).upper(),
            chunk_size=read_int("PDF_ASSISTANT_CHUNK_SIZE", "1000"),
            chunk_overlap=read_int("PDF_ASSISTANT_CHUNK_OVERLAP", "100"),
            embedding_batch_size=read_int(
                "PDF_ASSISTANT_EMBEDDING_BATCH_SIZE",
                "64",
            ),
            retrieval_k=read_int("PDF_ASSISTANT_RETRIEVAL_K", "10"),
            retrieval_candidate_k=read_int(
                "PDF_ASSISTANT_RETRIEVAL_CANDIDATE_K",
                "30",
            ),
            retrieval_use_mmr=use_mmr,
            retrieval_mmr_lambda=read_float(
                "PDF_ASSISTANT_RETRIEVAL_MMR_LAMBDA",
                "0.5",
            ),
            retrieval_confidence_threshold=read_float(
                "PDF_ASSISTANT_RETRIEVAL_CONFIDENCE_THRESHOLD",
                "0.0",
            ),
        )

    def get_api_key(self) -> str | None:
        if self.openai_api_key is None:
            return None
        return self.openai_api_key.get_secret_value()
