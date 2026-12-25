"""Public exceptions raised by PDF Assistant."""


class PDFAssistantError(Exception):
    """Base exception for package operations."""


class ConfigurationError(PDFAssistantError):
    """Raised when package configuration is invalid or incomplete."""


class PDFIngestionError(PDFAssistantError):
    """Raised when a PDF cannot be validated or ingested."""


class PDFValidationError(PDFIngestionError):
    """Raised when a PDF fails signature, size, or page-limit validation."""


class ProviderError(PDFAssistantError):
    """Raised when a configured chat or embedding provider fails."""


class AuthorizationError(PDFAssistantError):
    """Raised when a document or tenant scope is unauthorized."""
