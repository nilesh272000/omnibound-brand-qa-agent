"""Pinecone vector store with tenant isolation.

Tenant isolation is enforced in three layers (defence in depth):
  1. Every write and every query uses `namespace=tenant_id` -> Pinecone physically
     partitions data per namespace, so a query in one namespace cannot see another.
  2. Every query also carries a metadata filter `tenant_id == <tenant_id>`.
  3. Every match is re-checked in Python before it leaves this module.

The Pinecone SDK is synchronous, so calls run in a worker thread
(`asyncio.to_thread`) to keep the FastAPI event loop free.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel

from app.config import Settings
from app.errors import VectorStoreError

log = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 100


class ChunkRecord(BaseModel):
    """A chunk ready to be written: vector id, embedding and metadata."""

    id: str  # "{doc_id}-{chunk_index}" -> re-ingesting the same doc overwrites
    values: list[float]
    metadata: dict[str, Any]


class RetrievedChunk(BaseModel):
    """A chunk returned by a similarity search."""

    id: str
    text: str
    source: str
    brand: str
    doc_id: str
    chunk_index: int
    score: float


class PineconeStore:
    def __init__(self, index: Any, timeout: float = 15.0):
        # `index` is a pinecone Index (or a test double with the same methods).
        self._index = index
        self._timeout = timeout

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_settings(cls, settings: Settings) -> "PineconeStore":
        """Connect to Pinecone and create the index on first run if it doesn't exist."""
        from pinecone import Pinecone, ServerlessSpec

        pc = Pinecone(api_key=settings.pinecone_api_key)
        name = settings.pinecone_index_name
        if not pc.has_index(name):
            log.info("Creating Pinecone index %s (dim=%s)", name, settings.embedding_dimensions)
            pc.create_index(
                name=name,
                dimension=settings.embedding_dimensions,
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            )
        dim = pc.describe_index(name).dimension
        if dim != settings.embedding_dimensions:
            raise RuntimeError(
                f"Pinecone index '{name}' has dimension {dim}, but EMBEDDING_DIMENSIONS="
                f"{settings.embedding_dimensions}. Use a new index name or matching model."
            )
        return cls(pc.Index(name), timeout=settings.vector_db_timeout_seconds)

    # --------------------------------------------------------------- helpers
    async def _call(self, fn, /, **kwargs):
        try:
            return await asyncio.to_thread(fn, timeout=self._timeout, **kwargs)
        except Exception as exc:  # network errors, auth errors, timeouts ...
            log.exception("Pinecone call %s failed", getattr(fn, "__name__", fn))
            raise VectorStoreError(f"Vector database call failed: {type(exc).__name__}") from exc

    # ---------------------------------------------------------------- writes
    async def upsert(self, tenant_id: str, records: list[ChunkRecord]) -> int:
        for record in records:  # never write a chunk tagged for a different tenant
            if record.metadata.get("tenant_id") != tenant_id:
                raise ValueError(f"chunk {record.id} is not tagged for tenant {tenant_id}")
        for start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[start : start + UPSERT_BATCH_SIZE]
            await self._call(
                self._index.upsert,
                vectors=[{"id": r.id, "values": r.values, "metadata": r.metadata} for r in batch],
                namespace=tenant_id,
                show_progress=False,
            )
        return len(records)

    async def delete_stale_chunks(self, tenant_id: str, doc_id: str, keep: int) -> int:
        """If a document got shorter since the last ingest, remove its leftover chunks.

        Vector ids are "{doc_id}-{chunk_index}", so any id for this doc with
        chunk_index >= keep belongs to an older, longer version of the document.
        """
        existing = await self._list_ids(tenant_id, prefix=f"{doc_id}-")
        stale = [i for i in existing if int(i.rsplit("-", 1)[1]) >= keep]
        if stale:
            await self._call(self._index.delete, ids=stale, namespace=tenant_id)
        return len(stale)

    async def _list_ids(self, tenant_id: str, prefix: str) -> list[str]:
        def _collect(timeout: float) -> list[str]:
            ids: list[str] = []
            for page in self._index.list(prefix=prefix, namespace=tenant_id, timeout=timeout):
                # SDK versions differ: a page is either a list of ids or a ListResponse.
                if hasattr(page, "vectors"):
                    ids.extend(v.id for v in page.vectors)
                else:
                    ids.extend(page)
            return ids

        return await self._call(_collect)

    # ----------------------------------------------------------------- reads
    async def query(self, tenant_id: str, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        response = await self._call(
            self._index.query,
            vector=vector,
            top_k=top_k,
            namespace=tenant_id,  # layer 1: physical partition
            filter={"tenant_id": {"$eq": tenant_id}},  # layer 2: metadata filter
            include_metadata=True,
        )
        chunks: list[RetrievedChunk] = []
        for match in response.matches:
            md = match.metadata or {}
            if md.get("tenant_id") != tenant_id:  # layer 3: never trust, always verify
                log.error("Dropped cross-tenant match %s for tenant %s", match.id, tenant_id)
                continue
            chunks.append(
                RetrievedChunk(
                    id=match.id,
                    text=md.get("text", ""),
                    source=md.get("source", ""),
                    brand=md.get("brand", ""),
                    doc_id=md.get("doc_id", ""),
                    chunk_index=int(md.get("chunk_index", 0)),
                    score=float(match.score),
                )
            )
        return chunks

    async def count(self, tenant_id: str) -> int:
        stats = await self._call(self._index.describe_index_stats)
        namespaces = getattr(stats, "namespaces", None) or {}
        ns = namespaces.get(tenant_id)
        return int(getattr(ns, "vector_count", 0)) if ns else 0

    async def ping(self) -> str:
        stats = await self._call(self._index.describe_index_stats)
        return f"index reachable, {getattr(stats, 'total_vector_count', '?')} vectors total"
