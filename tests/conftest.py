import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingestion import Chunker
from app.main import Services, create_app
from app.vectorstore import PineconeStore
from tests.fakes import FakeEmbedder, FakeLLM, FakePineconeIndex

# Small hand-written fixture documents (test data only, not the demo corpus).
ASANA_DOC = (
    "Asana pricing review. Reviewers say Asana's paid plans start higher than Trello's, "
    "and the free tier is limited to small teams. Asana offers timelines, portfolios and "
    "workload views that justify the price for larger teams."
)
TRELLO_DOC = (
    "Trello pricing review. Trello is cheaper than Asana, with a generous free plan built "
    "around kanban boards. Reviewers say Trello pricing suits small teams, but advanced "
    "views need the Premium plan."
)


@pytest.fixture
def settings() -> Settings:
    # Explicit values; no .env or API keys are read in tests.
    return Settings(_env_file=None, openai_api_key="", pinecone_api_key="", embedding_dimensions=FakeEmbedder.DIM)


@pytest.fixture
def index() -> FakePineconeIndex:
    return FakePineconeIndex()


@pytest.fixture
def make_services(settings, index):
    def _make(llm=None) -> Services:
        return Services.build(
            settings=settings,
            store=PineconeStore(index),  # the real adapter, on a fake index
            llm=llm or FakeLLM(),
            embedder=FakeEmbedder(),
            chunker=Chunker(chunk_size=40, chunk_overlap=5, length_function=lambda t: len(t.split())),
        )

    return _make


@pytest.fixture
def client(make_services):
    with TestClient(create_app(make_services())) as c:
        yield c


@pytest.fixture
def ingest_payload() -> dict:
    return {
        "documents": [
            {"text": ASANA_DOC, "source": "https://example.com/asana-review", "brand": "Asana"},
            {"text": TRELLO_DOC, "source": "https://example.com/trello-review", "brand": "Trello"},
        ]
    }
