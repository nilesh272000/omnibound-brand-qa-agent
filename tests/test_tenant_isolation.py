"""Required test 1: data ingested for tenant A is never returned to tenant B."""

QUESTION = {"question": "What do reviewers say about Asana's pricing compared to Trello?"}


def test_tenant_b_never_sees_tenant_a_data(client, index, ingest_payload):
    # Tenant A (acme) ingests documents.
    r = client.post("/tenants/acme/ingest", json=ingest_payload)
    assert r.status_code == 200, r.text
    assert r.json()["documents_stored"] == 2

    # Sanity check: acme itself gets a grounded answer with citations.
    acme = client.post("/tenants/acme/ask", json=QUESTION).json()
    assert acme["found_in_corpus"] is True
    assert acme["citations"]

    # Tenant B (globex) asks the same question and gets nothing from acme.
    globex = client.post("/tenants/globex/ask", json=QUESTION).json()
    assert globex["found_in_corpus"] is False
    assert globex["citations"] == []
    assert globex["reason"] == "tenant_has_no_data"
    assert "Asana" not in globex["answer"]

    # Every query globex made was scoped to its own namespace AND filtered by tenant_id.
    globex_calls = [c for c in index.query_calls if c["namespace"] == "globex"]
    assert globex_calls, "globex query should have hit the vector store"
    assert all(c["filter"] == {"tenant_id": {"$eq": "globex"}} for c in globex_calls)
    assert all(c["namespace"] in {"acme", "globex"} for c in index.query_calls)


def test_tenant_b_with_its_own_data_still_cannot_see_tenant_a(client, ingest_payload):
    client.post("/tenants/acme/ingest", json=ingest_payload)
    client.post(
        "/tenants/globex/ingest",
        json={"documents": [{"text": "Globex internal memo about running shoes and marathon training plans.",
                             "source": "globex-memo", "brand": "Nike"}]},
    )

    globex = client.post("/tenants/globex/ask", json=QUESTION).json()
    cited_sources = {c["source"] for c in globex["citations"]}
    assert not cited_sources & {"https://example.com/asana-review", "https://example.com/trello-review"}
    assert globex["found_in_corpus"] is False


def test_reingesting_same_documents_does_not_duplicate(client, index, ingest_payload):
    first = client.post("/tenants/acme/ingest", json=ingest_payload).json()
    count_after_first = len(index.namespaces["acme"])
    second = client.post("/tenants/acme/ingest", json=ingest_payload).json()

    assert first["chunks_stored"] == second["chunks_stored"]
    assert len(index.namespaces["acme"]) == count_after_first
    assert client.get("/tenants/acme/stats").json()["vector_count"] == count_after_first
