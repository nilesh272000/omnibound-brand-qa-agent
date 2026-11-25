"""Clear error responses: LLM timeout, unreachable URL, invalid input."""

from fastapi.testclient import TestClient

from app.main import create_app
from tests.fakes import TimeoutLLM


def test_llm_timeout_returns_504(make_services, ingest_payload):
    with TestClient(create_app(make_services(TimeoutLLM()))) as client:
        client.post("/tenants/acme/ingest", json=ingest_payload)
        r = client.post("/tenants/acme/ask", json={"question": "Asana pricing?"})
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "llm_timeout"


def test_unreachable_url_returns_422(client):
    # .invalid is a reserved TLD that never resolves, so this fails fast offline too.
    r = client.post(
        "/tenants/acme/ingest",
        json={"documents": [{"url": "https://does-not-exist.invalid/page", "brand": "Asana"}]},
    )
    assert r.status_code == 422
    body = r.json()["error"]
    assert body["code"] == "url_unreachable"
    assert body["details"][0]["source"] == "https://does-not-exist.invalid/page"


def test_document_needs_url_or_text(client):
    r = client.post("/tenants/acme/ingest", json={"documents": [{"brand": "Asana"}]})
    assert r.status_code == 422


def test_bad_tenant_id_rejected(client):
    r = client.post("/tenants/acme%20corp/ask", json={"question": "Asana pricing?"})
    assert r.status_code == 422
