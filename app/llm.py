"""LLM and embedding calls (OpenAI via LangChain), with timeout/error mapping.

The agent only depends on the small `LLM` and `Embedder` protocols below, so the
tests can swap in fakes and run without an API key.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Protocol, TypeVar

import openai
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

from app.config import Settings
from app.errors import LLMTimeoutError, LLMUnavailableError

log = logging.getLogger(__name__)
T = TypeVar("T")


# ----------------------------------------------------------------------------
# Structured outputs
# ----------------------------------------------------------------------------
class GradeOut(BaseModel):
    relevant: bool = Field(description="True only if the excerpt helps answer the question")


class RewriteOut(BaseModel):
    question: str = Field(description="The rewritten, clearer search question")


class AnswerOut(BaseModel):
    answerable: bool = Field(description="False if the excerpts do not contain the answer")
    answer: str = Field(description="2-4 sentence answer with [n] citation markers")
    cited: list[int] = Field(description="Excerpt numbers actually used, e.g. [1, 3]")


# ----------------------------------------------------------------------------
# Interfaces used by the agent
# ----------------------------------------------------------------------------
class LLM(Protocol):
    async def grade(self, question: str, chunk_text: str) -> bool: ...
    async def rewrite(self, question: str) -> str: ...
    async def answer(self, question: str, excerpts: list[str]) -> AnswerOut: ...
    async def ping(self) -> str: ...


class Embedder(Protocol):
    async def embed_query(self, text: str) -> list[float]: ...
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether a text excerpt is relevant to a user's question. "
            "Answer relevant=true only if the excerpt contains information that helps "
            "answer the question (even partially). Topic overlap alone is not enough.",
        ),
        ("human", "Question: {question}\n\nExcerpt:\n{chunk}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's question so it works better for semantic search over "
            "articles about brands and products. Keep every brand/product name, expand "
            "abbreviations, and remove filler. Do not answer the question.",
        ),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about brands using ONLY the numbered excerpts provided. "
            "Do not use any outside knowledge. Write 2-4 sentences and cite excerpts inline "
            "like [1] or [2][3]. List the excerpt numbers you used in `cited`. If the "
            "excerpts do not contain the answer, set answerable=false and say the corpus "
            "does not cover it.",
        ),
        ("human", "Question: {question}\n\nExcerpts:\n{excerpts}"),
    ]
)


# ----------------------------------------------------------------------------
# Error mapping
# ----------------------------------------------------------------------------
async def guarded(coro: Awaitable[T], timeout: float, what: str) -> T:
    """Run a provider call with a hard timeout and translate errors to domain errors."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except (asyncio.TimeoutError, openai.APITimeoutError) as exc:
        raise LLMTimeoutError(f"The LLM provider timed out during {what}.") from exc
    except (openai.APIConnectionError, openai.APIStatusError) as exc:
        raise LLMUnavailableError(f"The LLM provider failed during {what}: {type(exc).__name__}") from exc


# ----------------------------------------------------------------------------
# OpenAI implementations
# ----------------------------------------------------------------------------
class OpenAILLM:
    def __init__(self, settings: Settings):
        self._timeout = settings.llm_timeout_seconds
        self._model_name = settings.llm_model
        self._api_key = settings.openai_api_key
        self._base_url = settings.openai_base_url
        chat = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
            base_url=settings.openai_base_url,
        )
        self._grader = GRADE_PROMPT | chat.with_structured_output(GradeOut)
        self._rewriter = REWRITE_PROMPT | chat.with_structured_output(RewriteOut)
        self._answerer = ANSWER_PROMPT | chat.with_structured_output(AnswerOut)

    async def grade(self, question: str, chunk_text: str) -> bool:
        out = await guarded(
            self._grader.ainvoke({"question": question, "chunk": chunk_text}), self._timeout, "grading"
        )
        return out.relevant

    async def rewrite(self, question: str) -> str:
        out = await guarded(self._rewriter.ainvoke({"question": question}), self._timeout, "rewrite")
        return out.question.strip() or question

    async def answer(self, question: str, excerpts: list[str]) -> AnswerOut:
        numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(excerpts, start=1))
        return await guarded(
            self._answerer.ainvoke({"question": question, "excerpts": numbered}),
            self._timeout,
            "answer generation",
        )

    async def ping(self) -> str:
        client = openai.AsyncOpenAI(api_key=self._api_key, base_url=self._base_url, timeout=5.0, max_retries=0)
        await guarded(client.models.retrieve(self._model_name), 8.0, "health check")
        return f"model {self._model_name} reachable"


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        self._timeout = settings.llm_timeout_seconds
        self._emb = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            dimensions=settings.embedding_dimensions,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
            base_url=settings.openai_base_url,
            # Chunks are ~400 tokens, far below the model limit, so skip the client-side
            # token check (it downloads a tokenizer file, which firewalls often block).
            check_embedding_ctx_length=False,
        )

    async def embed_query(self, text: str) -> list[float]:
        return await guarded(self._emb.aembed_query(text), self._timeout, "embedding")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Many chunks can take longer than one call; allow proportionally more time.
        budget = self._timeout * max(1, len(texts) // 100 + 1)
        return await guarded(self._emb.aembed_documents(texts), budget, "embedding")
