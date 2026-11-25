"""Pydantic models for every request and response body."""

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator

# tenant_id becomes a Pinecone namespace, so keep it to a safe character set.
TENANT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


# ----------------------------------------------------------------------------
# Ingest
# ----------------------------------------------------------------------------
class DocumentIn(BaseModel):
    """One document: either a `url` we fetch, or raw `text` that is already provided."""

    url: HttpUrl | None = None
    text: str | None = Field(default=None, min_length=1)
    brand: str = Field(min_length=1, max_length=100)
    source: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def exactly_one_of_url_or_text(self) -> "DocumentIn":
        if (self.url is None) == (self.text is None):
            raise ValueError("each document needs exactly one of 'url' or 'text'")
        return self


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=50)


class IngestedDocument(BaseModel):
    doc_id: str
    source: str
    brand: str
    chunks: int
    stale_chunks_removed: int = 0


class FailedDocument(BaseModel):
    source: str
    error: str


class IngestResponse(BaseModel):
    documents_stored: int
    chunks_stored: int
    documents: list[IngestedDocument] = []
    failed_documents: list[FailedDocument] = []


# ----------------------------------------------------------------------------
# Ask
# ----------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    source: str
    brand: str
    chunk_text: str
    doc_id: str
    chunk_index: int
    score: float | None = None


class TraceEntry(BaseModel):
    node: str
    detail: str


class AskResponse(BaseModel):
    answer: str
    found_in_corpus: bool
    citations: list[Citation] = []
    trace: list[TraceEntry] = []
    reason: Literal["answered", "not_in_corpus", "tenant_has_no_data"] = "answered"


# ----------------------------------------------------------------------------
# Stats / health / errors
# ----------------------------------------------------------------------------
class TenantStats(BaseModel):
    tenant_id: str
    vector_count: int


class ComponentHealth(BaseModel):
    reachable: bool
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    vector_db: ComponentHealth
    llm: ComponentHealth


class ErrorBody(BaseModel):
    code: str
    message: str
    details: object | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
