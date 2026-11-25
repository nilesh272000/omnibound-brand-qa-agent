"""FastAPI app: routes, dependency wiring and error handlers."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Path, Request
from fastapi.responses import JSONResponse

from app.agent.graph import build_graph, run_agent
from app.config import Settings, get_settings
from app.errors import AppError
from app.ingestion import Chunker, IngestionService
from app.llm import LLM, Embedder, OpenAIEmbedder, OpenAILLM
from app.schemas import (
    TENANT_ID_PATTERN,
    AskRequest,
    AskResponse,
    ComponentHealth,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    TenantStats,
)
from app.vectorstore import PineconeStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("brand-qa")

TenantId = Path(pattern=TENANT_ID_PATTERN, description="Customer id; also the Pinecone namespace")
ERRORS = {code: {"model": ErrorResponse} for code in (422, 503, 504)}


@dataclass
class Services:
    settings: Settings
    store: PineconeStore
    llm: LLM
    embedder: Embedder
    ingestion: IngestionService
    graph: object

    @classmethod
    def build(
        cls,
        settings: Settings,
        store: PineconeStore,
        llm: LLM,
        embedder: Embedder,
        chunker: Chunker,
    ) -> "Services":
        return cls(
            settings=settings,
            store=store,
            llm=llm,
            embedder=embedder,
            ingestion=IngestionService(store, embedder, chunker, settings),
            graph=build_graph(llm, embedder, store, settings),
        )

    @classmethod
    def from_env(cls) -> "Services":
        settings = get_settings()
        missing = [
            k.upper()
            for k in ("openai_api_key", "pinecone_api_key")
            if not getattr(settings, k) or getattr(settings, k).endswith("...")  # placeholder from .env.example
        ]
        if missing:
            raise RuntimeError(f"Missing or placeholder keys in .env: {', '.join(missing)}")
        return cls.build(
            settings=settings,
            store=PineconeStore.from_settings(settings),
            llm=OpenAILLM(settings),
            embedder=OpenAIEmbedder(settings),
            chunker=Chunker(settings.chunk_size_tokens, settings.chunk_overlap_tokens),
        )


def create_app(services: Services | None = None) -> FastAPI:
    """`services` is injected by the tests; in production it is built from env vars."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or Services.from_env()
        yield

    app = FastAPI(
        title="Omnibound Brand Q&A Agent",
        version="1.0.0",
        description="Multi-tenant RAG service: ingest brand content, ask grounded questions.",
        lifespan=lifespan,
    )

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        body = ErrorResponse(error={"code": exc.code, "message": exc.message, "details": exc.details})
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    def svc(request: Request) -> Services:
        return request.app.state.services

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health(request: Request) -> HealthResponse:
        s = svc(request)

        async def check(coro) -> ComponentHealth:
            try:
                return ComponentHealth(reachable=True, detail=await coro)
            except Exception as exc:  # report, never crash the health endpoint
                return ComponentHealth(reachable=False, detail=getattr(exc, "message", str(exc)))

        vector_db, llm = await asyncio.gather(check(s.store.ping()), check(s.llm.ping()))
        status = "ok" if vector_db.reachable and llm.reachable else "degraded"
        return HealthResponse(status=status, vector_db=vector_db, llm=llm)

    @app.post(
        "/tenants/{tenant_id}/ingest",
        response_model=IngestResponse,
        responses=ERRORS,
        tags=["tenants"],
    )
    async def ingest(request: Request, body: IngestRequest, tenant_id: str = TenantId) -> IngestResponse:
        return await svc(request).ingestion.ingest(tenant_id, body.documents)

    @app.post(
        "/tenants/{tenant_id}/ask",
        response_model=AskResponse,
        responses=ERRORS,
        tags=["tenants"],
    )
    async def ask(request: Request, body: AskRequest, tenant_id: str = TenantId) -> AskResponse:
        return await run_agent(svc(request).graph, tenant_id, body.question.strip())

    @app.get("/tenants/{tenant_id}/stats", response_model=TenantStats, responses=ERRORS, tags=["tenants"])
    async def stats(request: Request, tenant_id: str = TenantId) -> TenantStats:
        """Vector count for the tenant's namespace (Pinecone stats lag a few seconds)."""
        return TenantStats(tenant_id=tenant_id, vector_count=await svc(request).store.count(tenant_id))

    return app


app = create_app()
