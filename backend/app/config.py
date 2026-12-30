"""Validated application settings loaded from the environment."""

from pathlib import Path
from typing import Self

from pydantic import Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Connection settings and resource limits for local ingestion."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    qdrant_url: HttpUrl = "http://127.0.0.1:6333"
    qdrant_collection: str = Field(default="repomind_chunks", min_length=1)
    qdrant_timeout_seconds: int = Field(default=10, ge=1, le=120)
    clone_timeout_seconds: int = Field(default=60, ge=1, le=600)
    max_repo_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_files: int = Field(default=5000, ge=1, le=100000)
    max_file_bytes: int = Field(default=256 * 1024, ge=1)
    max_source_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    chunk_size_chars: int = Field(default=1200, ge=128, le=32000)
    chunk_overlap_chars: int = Field(default=120, ge=0, le=10000)
    max_chunks: int = Field(default=20000, ge=1, le=1000000)
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", min_length=1)
    embedding_batch_size: int = Field(default=8, ge=1, le=128)
    embedding_cache_dir: Path = BACKEND_DIR / "data" / "embedding-models"
    embedding_local_files_only: bool = False
    repository_cache_dir: Path = BACKEND_DIR / "data" / "repositories"
    index_state_dir: Path = BACKEND_DIR / "data" / "indexes"
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    retrieval_min_score: float = Field(default=0.15, ge=-1, le=1)
    max_context_chars: int = Field(default=12000, ge=256, le=100000)
    max_context_sources: int = Field(default=6, ge=1, le=50)
    max_question_tokens: int = Field(default=255, ge=1, le=255)
    # Older .env files may specify an additional character ceiling.
    max_question_chars: int | None = Field(default=None, ge=1, le=20000)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_timeout_seconds: int = Field(default=60, ge=1, le=180)
    gemini_max_output_tokens: int = Field(default=2048, ge=256, le=8192)

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_SIZE_CHARS.")
        return self
