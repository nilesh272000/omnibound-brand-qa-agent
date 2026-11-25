# Video walkthrough script (target 11 minutes)

Follows the order in brief section D.1. **Before recording:** start the service, close any `.env` tab, hide your terminal history, and set the editor font to 16+.

Have two windows ready:
- **Terminal**, at the repo root.
- **VS Code** with these tabs open in order: `README.md`, `app/main.py`, `app/ingestion.py`, `app/vectorstore.py`, `app/agent/graph.py`, `tests/`.

Do one dry run. Run `./scripts/demo.sh` once the day before so the Pinecone index already exists.

---

## 0:00–0:30 Intro

> "Hi, I'm Mangesh. This is my Brand Q&A Agent: a multi-tenant RAG service in FastAPI with a LangGraph agent and Pinecone, using OpenAI for the LLM and embeddings. I'll run the five scenarios from the brief first, then walk through the code, run the tests, and finish with trade-offs."

## 0:30–1:15 1. Start the service

Terminal: `docker compose up --build`. Wait for `Application startup complete`.

Second terminal: `./scripts/demo.sh`, which pauses at each step. Step 1 shows `/health`.

> "One command starts it. On first start the app creates the Pinecone index if it's missing and checks that the index dimension matches the embedding model. `/health` actually pings Pinecone and the OpenAI model, and reports `degraded` instead of crashing if one is down."

## 1:15–2:30 2. Ingest twice

Step 2a: point out `documents_stored`, `chunks_stored`, the per-document `doc_id`, and then the `vector_count` from `/stats`.

Step 2b: the same request again. `chunks_stored` is the same and `vector_count` **did not grow**.

> "doc_id is a SHA-256 of the normalised URL, and each vector id is doc_id-chunk_index. So the second run overwrites the same ids instead of adding new ones. If a page had become shorter, the leftover chunks would be deleted. You can see `stale_chunks_removed` per document."

If any URL failed, point at `failed_documents`: "partial failures are reported per URL, and the rest are still stored."

## 2:30–3:30 3. Normal question

Step 3: "What do reviewers say about Asana's pricing compared to Trello?"

> "The trace shows the path: retrieve found 5 chunks, grade kept the relevant ones and rejected the rest, and answer generated from them. The answer has [n] markers, and the citations list only the excerpts the model actually cited, each with its URL, brand, chunk text and similarity score."

## 3:30–4:15 4. Off-topic question

Step 4: "What is the capital of France?"

> "`found_in_corpus` is false and citations are empty. The trace shows retrieve and grade with zero relevant, then the rewrite with the rewritten query, a second retrieve and grade, and then not_found. It does not say Paris. The answer prompt only allows the excerpts, and on top of that the answer node can itself decline with answerable=false."

## 4:15–4:45 5. Different tenant

Step 5: the same question as `globex`.

> "globex gets nothing: `reason: tenant_has_no_data`. Its namespace is empty, so the graph doesn't waste an LLM call rewriting. It goes straight to not_found."

Optional, 10 seconds: show the bonus step, the unreachable URL returning 422 with a clear code.

## 4:45–9:15 6. Code walkthrough

**Structure and framework (≈45 s):** `README.md` layout block, then `app/main.py`.

> "Small modules: config, schemas, ingestion, vectorstore, llm, and the agent graph. I chose FastAPI over Django because this is a JSON-only API with no ORM, admin or templates. Almost all the time is spent waiting on OpenAI and Pinecone, so async-native matters, and Pydantic models give validation and OpenAPI docs for free. `Services` is the dependency container. Production builds it from env vars, and tests inject fakes."

Mention: every body is a Pydantic model (`schemas.py`), the tenant_id path is regex-validated because it becomes a namespace, and AppErrors map to one error shape.

**Ingestion (≈1 min):** `app/ingestion.py`
- `compute_doc_id` and `normalize_url`.
- `Chunker`. Read the docstring reasoning:
  - 400 tokens with 50 overlap. One chunk is about one review section, so its embedding is focused.
  - The overlap protects sentences cut at a boundary.
  - Splitting is by tokens rather than characters because that's what the embedding model sees.
  - Separators are tried in order: paragraph, line, sentence, word.
- The metadata dict: `tenant_id, doc_id, chunk_index, source, brand, text, title`.
- `ingest()`: concurrent fetch with httpx, trafilatura extraction in a thread, one batched embedding call, upsert, then stale cleanup.

**Graph (≈1.5 min):** `app/agent/graph.py`
- `AgentState`: point at `trace` with `operator.add`. "Each node returns one trace entry and LangGraph appends it."
- `route_after_grade`: "the conditional edge, a pure function."
- The nodes:
  - `retrieve`: embeds `search_query`.
  - `grade`: 5 concurrent yes/no calls with structured output, against the *original* question.
  - `rewrite`: increments `retry_count`.
  - `answer`: numbered excerpts, cited indices become citations, and it can still refuse.
  - `not_found`.
- `build_graph` wiring, including `add_conditional_edges`.

> "The brief describes three nodes and a decision. I made rewrite and not_found real nodes because a LangGraph routing function isn't allowed to modify state, and the retry has to change the query and the counter. It also means every step shows up in the trace."

**Tenant isolation (≈45 s):** `app/vectorstore.py`, `query()`

> "Three layers: namespace per tenant, a metadata filter on tenant_id, and a re-check of every match in Python before it leaves the adapter. Writes also refuse a chunk tagged for another tenant."

## 9:15–9:45 7. Tests

Terminal: `docker compose exec api python -m pytest -v`, or locally `python -m pytest -v` with no `.env`.

> "These run with no API key and no network. The fake Pinecone index implements namespaces and filters, and the real PineconeStore runs on top of it, so the isolation test exercises the production isolation code. The decision tests cover the routing function directly, and also full graph runs asserting the exact node path: answer, retry-then-answer, and retry-then-not-found."

## 9:45–11:00 8. Reflection (be honest; this is scored)

- **Trade-off:** "I grade each chunk with an LLM call. That's the most precise and honest option and easy to explain in the trace, but a bad question costs up to 12 LLM calls. I parallelised grading to keep latency down. In production I'd use a cross-encoder reranker or one batched grading call."
- **Rough or unfinished:**
  - "There's no authentication. tenant_id comes from the URL, so anyone who knows a tenant id can query it. In production the tenant must come from the auth token."
  - "Each document has a single brand, although comparison articles discuss several brands."
- **With more time:**
  - "A small golden question set to measure retrieval hit-rate and faithfulness before tuning chunk size."
  - "Per-chunk brand tagging so you can ask about one brand."
  - "Hybrid sparse+dense search, because brand names are exact-match terms."
  - "Ingestion as a background job."

> "Thanks for watching."

---

# Interview prep: questions you're likely to get

**Why `asyncio.to_thread` for Pinecone?**
The Pinecone `Index` client is synchronous. Calling it directly inside an `async def` would block the event loop for every other request, so it runs in a worker thread. `IndexAsyncio` exists as an alternative.

**Why is grading done with the original question, not the rewritten one?**
The rewrite is only a better *search query*. Relevance must be judged against what the user actually asked, otherwise a drifting rewrite could let in off-topic chunks.

**What if the LLM marks chunks relevant but they don't contain the answer?**
`AnswerOut.answerable=false`. The answer node then returns `found_in_corpus=false` with no citations.

**What stops `[7]` being cited when there are only 3 chunks?**
`cited_idx` keeps only indices in `1..len(chunks)`. If nothing valid remains, it falls back to all relevant chunks.

**How does `trace` accumulate?**
It's declared as `Annotated[list, operator.add]` in the state. LangGraph merges each node's returned list into the existing one with `+`.

**Why is `retry_count` checked against `max_retries` and not hard-coded to 0?**
It's configurable through the `MAX_RETRIES` env var. With the default of 1 it behaves exactly as the spec says.

**Why does an empty tenant skip the retry?**
A top-k query on a non-empty namespace always returns some matches. Zero retrieved therefore means the namespace is empty, and no rewrite can change that.

**Same text sent with a different `source`?**
Same `doc_id`, because a text document's id is a hash of its text. It overwrites, and the metadata takes the latest values.

**Same URL with `#section` or a trailing `/`?**
`normalize_url` strips both, so it gets the same `doc_id`.

**What happens on partial ingest failure?**
The good documents are stored and the bad ones are listed in `failed_documents`. Only when *all* documents fail does it return 422 `url_unreachable`.

**Where do timeouts happen?**
- OpenAI client `timeout` with `max_retries=1`.
- A hard `asyncio.wait_for` in `guarded()`, mapped to `LLMTimeoutError`, which returns 504.
- Pinecone calls get a `timeout` argument, and failures map to 503.
- URL fetch uses an httpx timeout, which produces a per-URL failure.

**Why `text-embedding-3-small` at 1536 dimensions?**
It's cheap and strong for English retrieval. The index is created with the matching dimension, and startup fails loudly on a mismatch.

**Cosine metric?**
OpenAI embeddings are normalised, and cosine is the standard choice for them.

**How would you scale to many tenants?**
Pinecone serverless supports very many namespaces. Ingestion would move to a queue, and an embedding cache keyed by chunk hash would avoid re-embedding unchanged pages.
