"""Required test 2: the conditional edge.

relevant chunks -> answer; none relevant -> retry (rewrite); none after retry -> not found.
Tested twice: as a pure routing function, and end-to-end through the compiled graph.
"""

import pytest

from app.agent.graph import initial_state, route_after_grade, run_agent
from app.vectorstore import RetrievedChunk
from tests.fakes import ScriptedLLM

CHUNK = RetrievedChunk(id="d-0", text="some text", source="s", brand="b", doc_id="d", chunk_index=0, score=0.9)


def state(retrieved, relevant, retry_count):
    s = initial_state("acme", "q")
    s.update(retrieved_chunks=retrieved, relevant_chunks=relevant, retry_count=retry_count)
    return s


# --- 1. Pure routing function -------------------------------------------------
def test_route_relevant_chunks_go_to_answer():
    assert route_after_grade(state([CHUNK], [CHUNK], 0)) == "answer"


def test_route_nothing_relevant_first_time_retries():
    assert route_after_grade(state([CHUNK], [], 0)) == "rewrite"


def test_route_nothing_relevant_after_retry_is_not_found():
    assert route_after_grade(state([CHUNK], [], 1)) == "not_found"


def test_route_empty_tenant_does_not_retry():
    assert route_after_grade(state([], [], 0)) == "not_found"


# --- 2. Through the real compiled graph ---------------------------------------
@pytest.fixture
async def ingested(make_services, ingest_payload):
    from app.schemas import IngestRequest

    async def _run(llm):
        svc = make_services(llm)
        await svc.ingestion.ingest("acme", IngestRequest(**ingest_payload).documents)
        return svc

    return _run


def nodes(resp):
    return [t.node for t in resp.trace]


async def test_graph_answers_when_chunks_are_relevant(ingested):
    svc = await ingested(ScriptedLLM(relevant_rounds={0}))
    resp = await run_agent(svc.graph, "acme", "Asana pricing?")
    assert nodes(resp) == ["retrieve", "grade", "answer"]
    assert resp.found_in_corpus and resp.citations


async def test_graph_retries_once_then_answers(ingested):
    svc = await ingested(ScriptedLLM(relevant_rounds={1}))
    resp = await run_agent(svc.graph, "acme", "Asana pricing?")
    assert nodes(resp) == ["retrieve", "grade", "rewrite", "retrieve", "grade", "answer"]
    assert resp.found_in_corpus


async def test_graph_not_found_after_retry(ingested):
    svc = await ingested(ScriptedLLM(relevant_rounds=set()))
    resp = await run_agent(svc.graph, "acme", "What is the capital of France?")
    assert nodes(resp) == ["retrieve", "grade", "rewrite", "retrieve", "grade", "not_found"]
    assert resp.found_in_corpus is False
    assert resp.citations == []
    assert resp.reason == "not_in_corpus"
    assert "Paris" not in resp.answer
