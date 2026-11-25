"""Test doubles so the test-suite runs with no API keys and no network.

* FakePineconeIndex mimics the parts of the Pinecone Index API we use, including
  namespaces and `$eq` metadata filters. The production `PineconeStore` adapter
  runs unmodified on top of it, so the tests exercise the real isolation code.
* FakeEmbedder makes deterministic bag-of-words vectors.
* FakeLLM / ScriptedLLM replace OpenAI.
"""

from __future__ import annotations

import hashlib
import math
import re
from types import SimpleNamespace
from typing import Any

from app.errors import LLMTimeoutError
from app.llm import AnswerOut

STOPWORDS = {"what", "do", "does", "the", "about", "say", "says", "is", "of", "to", "and", "a", "an",
             "compared", "reviewers", "how", "which", "with", "for", "in", "on", "are"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOPWORDS and len(w) > 2}


# ----------------------------------------------------------------------------
# Vector DB
# ----------------------------------------------------------------------------
class FakePineconeIndex:
    def __init__(self) -> None:
        self.namespaces: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}
        self.query_calls: list[dict[str, Any]] = []

    def upsert(self, *, vectors, namespace="", show_progress=True, timeout=None):
        ns = self.namespaces.setdefault(namespace, {})
        for v in vectors:
            ns[v["id"]] = (list(v["values"]), dict(v["metadata"]))
        return SimpleNamespace(upserted_count=len(vectors))

    @staticmethod
    def _matches_filter(md: dict, flt: dict | None) -> bool:
        for key, cond in (flt or {}).items():
            if md.get(key) != cond["$eq"]:
                return False
        return True

    def query(self, *, vector, top_k, namespace="", filter=None, include_metadata=False, timeout=None):
        self.query_calls.append({"namespace": namespace, "filter": filter, "top_k": top_k})
        scored = []
        for vid, (values, md) in self.namespaces.get(namespace, {}).items():
            if self._matches_filter(md, filter):
                dot = sum(a * b for a, b in zip(vector, values))
                scored.append(SimpleNamespace(id=vid, score=dot, metadata=md if include_metadata else None))
        scored.sort(key=lambda m: m.score, reverse=True)
        return SimpleNamespace(matches=scored[:top_k])

    def list(self, *, prefix=None, namespace="", timeout=None):
        yield [vid for vid in self.namespaces.get(namespace, {}) if vid.startswith(prefix or "")]

    def delete(self, *, ids, namespace="", timeout=None):
        for vid in ids:
            self.namespaces.get(namespace, {}).pop(vid, None)

    def describe_index_stats(self, *, timeout=None, filter=None):
        return SimpleNamespace(
            namespaces={ns: SimpleNamespace(vector_count=len(v)) for ns, v in self.namespaces.items()},
            total_vector_count=sum(len(v) for v in self.namespaces.values()),
        )


# ----------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------
class FakeEmbedder:
    DIM = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for w in words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


# ----------------------------------------------------------------------------
# LLMs
# ----------------------------------------------------------------------------
class FakeLLM:
    """Grades a chunk relevant if it shares a meaningful word with the question."""

    def __init__(self) -> None:
        self.rewrites = 0

    async def grade(self, question: str, chunk_text: str) -> bool:
        return bool(words(question) & words(chunk_text))

    async def rewrite(self, question: str) -> str:
        self.rewrites += 1
        return f"{question} (rephrased)"

    async def answer(self, question: str, excerpts: list[str]) -> AnswerOut:
        return AnswerOut(answerable=True, answer=f"Grounded answer from {len(excerpts)} excerpts [1].", cited=[1])

    async def ping(self) -> str:
        return "fake llm"


class ScriptedLLM(FakeLLM):
    """Grades every chunk relevant or not depending on the retrieval round.

    `relevant_rounds={1}` means: nothing relevant on the first try, everything
    relevant after the question has been rewritten once.
    """

    def __init__(self, relevant_rounds: set[int]) -> None:
        super().__init__()
        self.relevant_rounds = relevant_rounds

    async def grade(self, question: str, chunk_text: str) -> bool:
        return self.rewrites in self.relevant_rounds


class TimeoutLLM(FakeLLM):
    async def grade(self, question: str, chunk_text: str) -> bool:
        raise LLMTimeoutError("The LLM provider timed out during grading.")
