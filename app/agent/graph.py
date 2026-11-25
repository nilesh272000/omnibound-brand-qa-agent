"""The /ask agent, built as a LangGraph StateGraph.

    START -> retrieve -> grade --(route_after_grade)--> answer    -> END
                ^                     |              -> not_found -> END
                |                     v
                +-------------- rewrite (retry_count += 1)

The conditional edge `route_after_grade` is a pure function of the state:
  * relevant chunks found                    -> answer
  * nothing relevant, no retry yet           -> rewrite -> retrieve again
  * nothing relevant after the retry         -> not_found (found_in_corpus = false)
  * tenant namespace is empty (0 retrieved)  -> not_found straight away; a rewritten
    question cannot find anything in an empty namespace, so retrying would only
    waste an LLM call.

`rewrite` and `not_found` are nodes (not logic inside the edge) because LangGraph
routing functions must not change state; making them nodes also gives each step
its own trace entry.
"""

from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.llm import LLM, Embedder
from app.schemas import AskResponse, Citation, TraceEntry
from app.vectorstore import PineconeStore, RetrievedChunk

NOT_IN_CORPUS_ANSWER = (
    "I couldn't find information about this in the documents ingested for this tenant, "
    "so I can't answer it without guessing."
)


class AgentState(TypedDict):
    tenant_id: str
    question: str  # the user's original question (used for grading and answering)
    search_query: str  # what we embed; replaced by the rewritten question on retry
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    retry_count: int
    answer: str
    found_in_corpus: bool
    citations: list[dict[str, Any]]
    reason: str
    # Reducer: each node returns a one-item list and LangGraph appends it.
    trace: Annotated[list[dict[str, str]], operator.add]


def step(node: str, detail: str) -> list[dict[str, str]]:
    return [{"node": node, "detail": detail}]


# ----------------------------------------------------------------------------
# Conditional edge (pure function -> easy to unit test)
# ----------------------------------------------------------------------------
Route = Literal["answer", "rewrite", "not_found"]


def route_after_grade(state: AgentState, max_retries: int = 1) -> Route:
    if state["relevant_chunks"]:
        return "answer"
    if not state["retrieved_chunks"] and state["retry_count"] == 0:
        return "not_found"  # tenant has no data at all
    if state["retry_count"] < max_retries:
        return "rewrite"
    return "not_found"


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def build_graph(llm: LLM, embedder: Embedder, store: PineconeStore, settings: Settings):
    top_k = settings.retrieval_top_k

    async def retrieve(state: AgentState) -> dict:
        vector = await embedder.embed_query(state["search_query"])
        chunks = await store.query(state["tenant_id"], vector, top_k=top_k)
        detail = f"{len(chunks)} chunks retrieved"
        if state["retry_count"]:
            detail += f" for rewritten query '{state['search_query']}'"
        return {"retrieved_chunks": chunks, "trace": step("retrieve", detail)}

    async def grade(state: AgentState) -> dict:
        chunks = state["retrieved_chunks"]
        verdicts = await asyncio.gather(*(llm.grade(state["question"], c.text) for c in chunks))
        relevant = [c for c, ok in zip(chunks, verdicts) if ok]
        detail = f"{len(relevant)} relevant, {len(chunks) - len(relevant)} rejected"
        return {"relevant_chunks": relevant, "trace": step("grade", detail)}

    async def rewrite(state: AgentState) -> dict:
        new_query = await llm.rewrite(state["question"])
        retry = state["retry_count"] + 1
        return {
            "search_query": new_query,
            "retry_count": retry,
            "trace": step("rewrite", f"no relevant chunks; retry {retry}: '{new_query}'"),
        }

    async def answer(state: AgentState) -> dict:
        chunks = state["relevant_chunks"]
        out = await llm.answer(state["question"], [c.text for c in chunks])
        if not out.answerable:
            # Chunks looked relevant but the LLM could not answer from them: refuse honestly.
            return {
                "answer": out.answer or NOT_IN_CORPUS_ANSWER,
                "found_in_corpus": False,
                "citations": [],
                "reason": "not_in_corpus",
                "trace": step("answer", f"{len(chunks)} chunks did not contain the answer; refused"),
            }
        cited_idx = sorted({i for i in out.cited if 1 <= i <= len(chunks)}) or list(range(1, len(chunks) + 1))
        citations = [
            Citation(
                source=chunks[i - 1].source,
                brand=chunks[i - 1].brand,
                chunk_text=chunks[i - 1].text,
                doc_id=chunks[i - 1].doc_id,
                chunk_index=chunks[i - 1].chunk_index,
                score=round(chunks[i - 1].score, 4),
            ).model_dump()
            for i in cited_idx
        ]
        return {
            "answer": out.answer,
            "found_in_corpus": True,
            "citations": citations,
            "reason": "answered",
            "trace": step("answer", f"answer generated from {len(chunks)} chunks, cited {cited_idx}"),
        }

    async def not_found(state: AgentState) -> dict:
        if not state["retrieved_chunks"] and state["retry_count"] == 0:
            reason = "tenant_has_no_data"
            msg = f"No documents have been ingested for tenant '{state['tenant_id']}', so there is nothing to answer from."
            detail = "tenant has no ingested documents"
        else:
            reason = "not_in_corpus"
            msg = NOT_IN_CORPUS_ANSWER
            detail = f"no relevant chunks after {state['retry_count']} retry; not answering"
        return {
            "answer": msg,
            "found_in_corpus": False,
            "citations": [],
            "reason": reason,
            "trace": step("not_found", detail),
        }

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("answer", answer)
    g.add_node("not_found", not_found)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        lambda s: route_after_grade(s, settings.max_retries),
        {"answer": "answer", "rewrite": "rewrite", "not_found": "not_found"},
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("answer", END)
    g.add_edge("not_found", END)
    return g.compile()


def initial_state(tenant_id: str, question: str) -> AgentState:
    return AgentState(
        tenant_id=tenant_id,
        question=question,
        search_query=question,
        retrieved_chunks=[],
        relevant_chunks=[],
        retry_count=0,
        answer="",
        found_in_corpus=False,
        citations=[],
        reason="not_in_corpus",
        trace=[],
    )


async def run_agent(graph, tenant_id: str, question: str) -> AskResponse:
    final = await graph.ainvoke(initial_state(tenant_id, question))
    return AskResponse(
        answer=final["answer"],
        found_in_corpus=final["found_in_corpus"],
        citations=[Citation(**c) for c in final["citations"]],
        trace=[TraceEntry(**t) for t in final["trace"]],
        reason=final["reason"],
    )
