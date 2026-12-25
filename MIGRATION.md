# Migration Guide

## From the prototype

The prototype exposes top-level modules directly. In `0.1.0`, prefer:

```python
from pdf_assistant import PDFAssistant
```

The existing `PDFExtractor`, `RAGPipeline`, `PDFGraph`, and `app.py` modules remain
available for compatibility and will be moved fully behind the package API in a
later release.

## Environment variables

Copy `.env.example` to `.env`. In hosted deployments, inject secrets through the
environment or a secret provider instead of `.env`.

Important release limits:

```text
PDF_ASSISTANT_MAX_PDF_MB
PDF_ASSISTANT_MAX_PAGES
PDF_ASSISTANT_PROVIDER_TIMEOUT_SECONDS
PDF_ASSISTANT_PROVIDER_RETRIES
```
