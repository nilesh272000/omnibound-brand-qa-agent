# Omnibound Brand Q&A Agent

A multi-tenant RAG backend. It ingests web pages or text about brands into Pinecone and answers questions with a LangGraph agent that **grades** what it retrieved, **retries once** with a rewritten question, and **refuses** rather than invents when the corpus doesn't cover the question.

**Stack:** Python 3.11+ (3.12 recommended) · FastAPI · LangGraph + LangChain · Pinecone (serverless) · OpenAI (`gpt-4o-mini`, `text-embedding-3-small`)

---

## Quick start

```bash
cp .env.example .env              # add OPENAI_API_KEY and PINECONE_API_KEY
docker compose up --build         # one command; the Pinecone index is created on first start
curl localhost:8000/health
```

Without Docker: double-click `run_windows.bat` on Windows (see `START_HERE.txt`), or `./run.sh` on Mac/Linux. Interactive API docs: http://localhost:8000/docs

```bash
make ingest                       # ingest data/acme_corpus.json for tenant "acme"
./scripts/demo.sh                 # every request from the video, in order
python -m pytest -v               # tests: no API keys, no network
```

If a site blocks scraping on the day, run `python scripts/snapshot_corpus.py` once. It saves the page text to `data/acme_corpus_text.json`, and you can then run `./scripts/demo.sh data/acme_corpus_text.json`.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/tenants/{tenant_id}/ingest` | Fetch/accept documents → chunk → embed → upsert (idempotent) |
| `POST` | `/tenants/{tenant_id}/ask` | Run the agent; returns `answer`, `found_in_corpus`, `citations`, `trace`, `reason` |
| `GET` | `/tenants/{tenant_id}/stats` | Vector count in the tenant's namespace (used to show re-ingest doesn't grow) |
| `GET` | `/health` | Pings Pinecone and the OpenAI model; always 200, `status` = `ok` / `degraded` |

`tenant_id` must match `^[A-Za-z0-9_-]{1,64}$` because it becomes a Pinecone namespace.

**Error responses** have the shape `{"error": {"code", "message", "details"}}`:

| Situation | HTTP | `code` |
|---|---|---|
| All URLs unreachable / no readable text | 422 | `url_unreachable` (per-URL reasons in `details`) |
| Some URLs failed | 200 | the good ones are stored; failures are listed in `failed_documents` |
| Tenant has no data | 200 | `found_in_corpus=false`, `reason="tenant_has_no_data"` |
| LLM/embedding timeout | 504 | `llm_timeout` |
| LLM provider error | 503 | `llm_unavailable` |
| Pinecone error | 503 | `vector_store_unavailable` |
| Bad body / bad tenant id | 422 | FastAPI validation error |

## Project layout

```
app/
  main.py          FastAPI app, routes, error handlers, dependency wiring (Services)
  config.py        Settings from env vars (pydantic-settings)
  schemas.py       Pydantic request/response models
  ingestion.py     fetch → extract → doc_id → chunk → embed → upsert (+ stale-chunk cleanup)
  vectorstore.py   Pinecone adapter; the tenant-isolation code lives here
  llm.py           OpenAI LLM + embeddings, prompts, timeout/error mapping
  agent/graph.py   LangGraph StateGraph: state, nodes, conditional edge
tests/
  fakes.py                  Fake Pinecone index, embedder, LLMs
  test_tenant_isolation.py  Required test 1 (+ idempotent re-ingest)
  test_decision_logic.py    Required test 2 (routing function + full graph runs)
  test_errors.py            LLM timeout, bad URL, validation
data/acme_corpus.json       14 public PM-tool comparison pages
scripts/demo.sh, scripts/snapshot_corpus.py
```

## Design decisions

**FastAPI rather than Django.** This is a JSON-only service with no admin, no ORM and no templates, so Django's batteries would go unused. FastAPI is async-native, which matters here because every request waits on network I/O (OpenAI, Pinecone, page fetches). Its request/response models are Pydantic, so validation and the OpenAPI docs come for free.

**Pinecone.** The spec's default choice. It is managed and serverless with a free tier, and it has **namespaces**, which give clean physical per-tenant partitioning.

**Ingestion.**
- **Text extraction.** `trafilatura` extracts the main article text, falling back to BeautifulSoup if it finds nothing.
- **Chunking.** Text is split by **tokens**, 400 per chunk with 50 overlapping (about 12%). The splitter breaks at paragraph, then line, then sentence, then word boundaries.
  - 400 tokens is roughly one review section, such as a pricing paragraph or a pros/cons list. That's enough context to make sense on its own while staying on one topic, so its embedding stays sharp.
  - The overlap means a sentence cut at a boundary can still be found from either side.
  - Tokens rather than characters, so chunk size matches what the embedding model actually sees.
- **Metadata.** Every chunk carries `tenant_id, doc_id, chunk_index, source, brand, text` and `title` when known.

**Idempotency.**
- `doc_id` is the SHA-256 of the *normalised* URL (lowercase host, no `#fragment`, no trailing `/`) or of the raw text.
- Vector id is `{doc_id}-{chunk_index}`, so re-ingesting overwrites the same ids.
- If a page got shorter since last time, leftover chunk ids ≥ the new count are deleted (`delete_stale_chunks`).
- Duplicates *within* one request collapse because documents are keyed by `doc_id`.

**Tenant isolation** has three layers, all in `PineconeStore.query`:
1. `namespace=tenant_id` on every upsert and query.
2. A metadata filter `tenant_id == tenant_id` on every query.
3. A Python re-check that drops any match whose metadata tenant differs.

Writes also refuse chunks not tagged with the target tenant.

**Agent (LangGraph).**

```
START → retrieve → grade ─┬─ relevant chunks ───────────────► answer ────► END
            ▲             ├─ none relevant & retry_count=0 ─► rewrite ─┐
            └─────────────┼────────────────────────────────────────────┘
                          └─ none after retry / empty tenant ► not_found ► END
```

- **State.** A `TypedDict` with the spec's fields plus `search_query`, `citations` and `reason`. `trace` uses an `operator.add` reducer, so each node returns one entry and LangGraph appends it.
- **Routing.** `route_after_grade` is a pure function, so it can be unit-tested directly.
- **Extra nodes.** `rewrite` and `not_found` are nodes rather than logic inside the edge, because LangGraph routing functions can't modify state. As nodes, each also gets its own trace entry.
- **Grading.** Uses the *original* question; only retrieval uses the rewritten one. The 5 grading calls run concurrently (`asyncio.gather`) with structured output (`{relevant: bool}`).
- **Answering.** Excerpts are numbered, the answer must cite `[n]`, and the model returns which excerpts it used, so citations are only the chunks actually cited. The model can also return `answerable=false`. That is a second guard against answering from chunks that looked relevant but don't contain the answer.
- **Empty tenant.** If the tenant's namespace is empty (0 chunks retrieved), the graph skips the pointless rewrite and goes straight to `not_found` with `reason="tenant_has_no_data"`.

**Async.** OpenAI calls use LangChain `ainvoke`/`aembed_*`, and URLs are fetched concurrently with `httpx.AsyncClient`. The Pinecone SDK and HTML parsing are synchronous, so they run in `asyncio.to_thread` to keep the event loop free. Every provider call has a hard `asyncio.wait_for` timeout that maps to a 504.

**Tests.**
- The production `PineconeStore` runs unmodified on a fake index that implements namespaces and `$eq` filters. That means the isolation test exercises the real isolation code.
- The embedder is a deterministic bag-of-words hash, and the LLMs are scripted fakes.

## Known limitations / next steps

- **No authentication.** `tenant_id` comes from the URL path. In production the tenant must come from the caller's auth token (for example a JWT claim), never from the path.
- **One `brand` per document**, although comparison articles discuss several brands. Next step: tag each chunk with the brands it mentions and allow brand-filtered retrieval.
- **Grading cost.** Grading is one LLM call per chunk: up to 10 grading calls plus a rewrite and an answer per question. Next step: a cross-encoder reranker or one batched grading call.
- **Dense-only retrieval.** Exact brand names would benefit from hybrid search (sparse BM25 plus dense vectors).
- **Synchronous ingestion.** It runs inside the request. Large batches belong in a background job queue.
- **No retrieval evaluation set yet.** Next step: a small golden Q&A set measuring hit-rate and faithfulness.
- **Eventual consistency.** Pinecone stats lag a few seconds after an upsert.
