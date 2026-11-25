"""All configuration comes from environment variables (or a local .env file).

Nothing secret is hard-coded. See .env.example for the full list.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Secrets -------------------------------------------------------------
    openai_api_key: str = Field(default="", description="OpenAI API key")
    pinecone_api_key: str = Field(default="", description="Pinecone API key")
    openai_base_url: str | None = None  # optional: Azure/proxy/compatible endpoint

    # --- Pinecone ------------------------------------------------------------
    pinecone_index_name: str = "omnibound-brand-qa"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- Models --------------------------------------------------------------
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536  # must match the Pinecone index dimension

    # --- RAG knobs -----------------------------------------------------------
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    retrieval_top_k: int = 5
    max_retries: int = 1  # how many times the agent may rewrite the question

    # --- Timeouts (seconds) --------------------------------------------------
    llm_timeout_seconds: float = 30.0
    fetch_timeout_seconds: float = 15.0
    vector_db_timeout_seconds: float = 15.0

    # --- Ingest limits -------------------------------------------------------
    min_document_chars: int = 200  # pages with less readable text are rejected


@lru_cache
def get_settings() -> Settings:
    return Settings()
