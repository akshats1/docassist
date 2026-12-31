"""All settings in one typed object, read from env vars / the repo-root .env (names match .env.example)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Validated at start-up: a bad value (e.g. CHUNK_SIZE=abc) fails fast with a clear error."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    # LLM
    llm_provider: Literal["google", "anthropic", "openai"] = "google"  # anything else fails at start-up
    llm_model: str = "gemini-3.1-flash-lite"
    llm_temperature: float = Field(0.1, ge=0, le=2)
    llm_max_tokens: int = Field(512, ge=16, le=4096)
    google_api_key: SecretStr | None = None  # SecretStr: never printed in logs or repr
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    # Embeddings + vector store
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache_dir: Path = Path("data/fastembed_cache")
    chroma_dir: Path = Path("data/chroma")
    chroma_collection: str = "docassist"

    # RAG / cost guards
    chunk_size: int = Field(1000, ge=100, le=4000)
    chunk_overlap: int = Field(150, ge=0)
    retrieval_k: int = Field(4, ge=1, le=20)  # each chunk = input tokens = money
    # Two-stage retrieval: vector search finds RERANK_CANDIDATES, a cross-encoder keeps the best RETRIEVAL_K.
    # Empty RERANKER_MODEL = vector search only. Measured: hit@1 85 % -> 95 % (scripts/eval.py --rerank).
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(10, ge=1, le=50)
    summary_max_chars: int = Field(60_000, ge=1_000, le=400_000)  # whole-document summaries: ~15k tokens max
    max_upload_mb: int = Field(10, ge=1, le=50)
    max_pdf_pages: int = Field(300, ge=1, le=5000)  # parsing + embedding thousands of pages would hog the CPU
    upload_dir: Path = Path("data/uploads")

    # API
    cors_origins: str = "http://localhost:5173"  # comma-separated
    # Abuse protection: requests per client IP per minute (questions + summaries cost an LLM call each)
    asks_per_minute: int = Field(10, ge=1, le=1000)
    uploads_per_minute: int = Field(5, ge=1, le=1000)
    app_version: str = "dev"  # set to the deployed commit SHA in production; shown by /health
    # Demo: file names visitors can't delete or overwrite, e.g. the sample manual (comma-separated)
    protected_documents: str = ""

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        # Relative paths are relative to the repo root, not to wherever the process was started.
        for name in ("fastembed_cache_dir", "chroma_dir", "upload_dir"):
            path = getattr(self, name)
            if not path.is_absolute():
                setattr(self, name, REPO_ROOT / path)
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS_ORIGINS split into a list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def protected_document_set(self) -> set[str]:
        """PROTECTED_DOCUMENTS as a set of file names."""
        return {name.strip() for name in self.protected_documents.split(",") if name.strip()}


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process."""
    return Settings()
