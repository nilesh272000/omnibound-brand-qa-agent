"""Ingestion pipeline: fetch -> extract text -> doc_id -> chunk -> embed -> upsert.

Idempotency: the vector id is "{doc_id}-{chunk_index}" where doc_id is a SHA-256
of the (normalised) URL or of the raw text. Sending the same document again
overwrites the same vector ids instead of adding new ones, and leftover chunks
from an older, longer version of the document are deleted.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

import httpx
import trafilatura
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.errors import DocumentFetchError
from app.llm import Embedder
from app.schemas import DocumentIn, FailedDocument, IngestedDocument, IngestResponse
from app.vectorstore import ChunkRecord, PineconeStore

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 OmniboundBrandQA/1.0"
)


# ----------------------------------------------------------------------------
# doc_id
# ----------------------------------------------------------------------------
def normalize_url(url: str) -> str:
    """Same page -> same string: lowercase scheme/host, drop #fragment and trailing '/'."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def compute_doc_id(doc: DocumentIn) -> str:
    key = f"url:{normalize_url(str(doc.url))}" if doc.url else f"text:{doc.text.strip()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------------
def tiktoken_length() -> Callable[[str], int]:
    """Token counter matching OpenAI's tokenizer.

    tiktoken downloads its vocabulary file on first use. If that is blocked
    (offline machine, corporate firewall) fall back to ~4 characters per token,
    which is OpenAI's documented rule of thumb for English, instead of crashing.
    """
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")  # tokenizer used by OpenAI embedding models
        return lambda text: len(enc.encode(text))
    except Exception as exc:  # network/SSL errors from the download
        log.warning("tiktoken unavailable (%s); approximating tokens as len(text)/4", type(exc).__name__)
        return lambda text: max(1, len(text) // 4)


class Chunker:
    """Token-based recursive splitter.

    400 tokens (~300 words) with 50 tokens (~12%) overlap: big enough that a
    chunk holds a complete thought (a pricing paragraph, a pros/cons list), small
    enough that one chunk stays about one topic so its embedding is precise.
    The overlap keeps a sentence that straddles a boundary retrievable from
    either side. The splitter tries paragraph -> line -> sentence -> word breaks
    in that order, so it rarely cuts mid-sentence.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int, length_function: Callable[[str], int] | None = None):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=length_function or tiktoken_length(),
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",
        )

    def split(self, text: str) -> list[str]:
        return [c.strip() for c in self._splitter.split_text(text) if c.strip()]


# ----------------------------------------------------------------------------
# Fetching + text extraction
# ----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def extract_readable_text(html: str) -> tuple[str, str | None]:
    """Main-article text via trafilatura; BeautifulSoup fallback for odd pages."""
    text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_recall=True)
    meta = trafilatura.extract_metadata(html)
    title = meta.title if meta else None
    if not text:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
            tag.decompose()
        text = soup.get_text("\n")
        title = title or (soup.title.string if soup.title else None)
    return clean_text(text or ""), title


async def fetch_url(client: httpx.AsyncClient, url: str, min_chars: int) -> tuple[str, str | None]:
    try:
        resp = await client.get(url)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise DocumentFetchError(f"{url} returned HTTP {exc.response.status_code}") from exc
    except httpx.TimeoutException as exc:
        raise DocumentFetchError(f"{url} timed out") from exc
    except httpx.HTTPError as exc:
        raise DocumentFetchError(f"{url} is unreachable ({type(exc).__name__})") from exc

    # HTML parsing is CPU-bound; keep it off the event loop.
    text, title = await asyncio.to_thread(extract_readable_text, resp.text)
    if len(text) < min_chars:
        raise DocumentFetchError(f"{url} has no readable article text ({len(text)} chars)")
    return text, title


# ----------------------------------------------------------------------------
# Service
# ----------------------------------------------------------------------------
@dataclass
class LoadedDocument:
    doc_id: str
    source: str
    brand: str
    text: str
    title: str | None = None


class IngestionService:
    def __init__(self, store: PineconeStore, embedder: Embedder, chunker: Chunker, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.chunker = chunker
        self.settings = settings

    async def _load(self, client: httpx.AsyncClient, doc: DocumentIn) -> LoadedDocument:
        doc_id = compute_doc_id(doc)
        if doc.url:
            text, title = await fetch_url(client, str(doc.url), self.settings.min_document_chars)
            source = doc.source or str(doc.url)
        else:
            text, title = clean_text(doc.text), None
            source = doc.source or f"text-{doc_id[:12]}"
        return LoadedDocument(doc_id=doc_id, source=source, brand=doc.brand, text=text, title=title)

    async def ingest(self, tenant_id: str, docs: list[DocumentIn]) -> IngestResponse:
        # 1. Fetch / load all documents concurrently; collect per-document failures.
        async with httpx.AsyncClient(
            timeout=self.settings.fetch_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en"},
        ) as client:
            results = await asyncio.gather(*(self._load(client, d) for d in docs), return_exceptions=True)

        loaded: dict[str, LoadedDocument] = {}  # keyed by doc_id -> duplicates in one request collapse
        failed: list[FailedDocument] = []
        for doc, result in zip(docs, results):
            if isinstance(result, DocumentFetchError):
                failed.append(FailedDocument(source=doc.source or str(doc.url), error=result.message))
            elif isinstance(result, BaseException):
                raise result
            else:
                loaded[result.doc_id] = result

        if not loaded:
            raise DocumentFetchError(
                "None of the documents could be fetched.", details=[f.model_dump() for f in failed]
            )

        # 2. Chunk + attach metadata.
        records_meta: list[tuple[str, dict]] = []
        chunk_counts: dict[str, int] = {}
        for doc in loaded.values():
            chunks = self.chunker.split(doc.text)
            chunk_counts[doc.doc_id] = len(chunks)
            for idx, chunk in enumerate(chunks):
                metadata = {
                    "tenant_id": tenant_id,
                    "doc_id": doc.doc_id,
                    "chunk_index": idx,
                    "source": doc.source,
                    "brand": doc.brand,
                    "text": chunk,
                }
                if doc.title:
                    metadata["title"] = doc.title
                records_meta.append((f"{doc.doc_id}-{idx}", metadata))

        # 3. Embed all chunks in one batched call, then upsert under the tenant namespace.
        texts = [m["text"] for _, m in records_meta]
        vectors = await self.embedder.embed_documents(texts) if texts else []
        records = [ChunkRecord(id=i, values=v, metadata=m) for (i, m), v in zip(records_meta, vectors)]
        await self.store.upsert(tenant_id, records)

        # 4. Remove leftover chunks if a document is shorter than last time.
        summaries = []
        for doc in loaded.values():
            removed = await self.store.delete_stale_chunks(tenant_id, doc.doc_id, keep=chunk_counts[doc.doc_id])
            summaries.append(
                IngestedDocument(
                    doc_id=doc.doc_id,
                    source=doc.source,
                    brand=doc.brand,
                    chunks=chunk_counts[doc.doc_id],
                    stale_chunks_removed=removed,
                )
            )

        log.info("tenant=%s stored %d docs / %d chunks", tenant_id, len(loaded), len(records))
        return IngestResponse(
            documents_stored=len(loaded),
            chunks_stored=len(records),
            documents=summaries,
            failed_documents=failed,
        )
