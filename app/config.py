from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True,
    )

    database_url: SecretStr = SecretStr("")
    postgres_host: str | None = None
    rag_db_port: int | None = Field(default=None, ge=1, le=65535)
    postgres_db: str | None = None
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    rag_api_key: SecretStr | None = None
    documents_dir: Path = ROOT / "RAG_documents" / "txt_files_for_semantic_chunking"
    decks_dir: Path = ROOT / "RAG_documents" / "Park Decks"
    embedding_model: str = Field(min_length=1)
    embedding_query_prefix: str = ""
    embedding_device: str | None = None
    reranker_model: str | None = None
    reranker_device: str | None = None
    reranker_enabled: bool = True
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    reranker_batch_size: int = Field(default=4, ge=1, le=64)
    reranker_max_length: int = Field(default=1024, ge=1)
    retrieval_top_k: int = Field(default=5, ge=1, le=8)
    comparison_top_k: int = Field(default=2, ge=1, le=8)
    retrieval_min_candidates: int = Field(default=12, ge=1)
    comparison_min_candidates: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def validate_configuration(self) -> Self:
        if not self.database_url.get_secret_value():
            fields = {
                "POSTGRES_HOST": self.postgres_host,
                "RAG_DB_PORT": self.rag_db_port,
                "POSTGRES_DB": self.postgres_db,
                "POSTGRES_USER": self.postgres_user,
                "POSTGRES_PASSWORD": self.postgres_password,
            }
            missing = [name for name, value in fields.items() if not value]
            if missing:
                raise ValueError(f"Set DATABASE_URL or complete the database settings. Missing: {', '.join(missing)}.")
            url = URL.create(
                "postgresql+psycopg", username=self.postgres_user,
                password=self.postgres_password.get_secret_value(), host=self.postgres_host,
                port=self.rag_db_port, database=self.postgres_db,
            )
            self.database_url = SecretStr(url.render_as_string(hide_password=False))
        if self.reranker_enabled and not self.reranker_model:
            raise ValueError("Set RERANKER_MODEL when reranking is enabled.")
        return self
