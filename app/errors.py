"""Domain errors. Each one maps to a clear HTTP error response in app/main.py."""

from typing import Any


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message = message
        self.details = details


class DocumentFetchError(AppError):
    """A URL could not be fetched or had no readable text."""

    status_code = 422
    code = "url_unreachable"


class LLMTimeoutError(AppError):
    status_code = 504
    code = "llm_timeout"


class LLMUnavailableError(AppError):
    status_code = 503
    code = "llm_unavailable"


class VectorStoreError(AppError):
    status_code = 503
    code = "vector_store_unavailable"
