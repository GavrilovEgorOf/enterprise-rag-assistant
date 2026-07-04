from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "enterprise-rag-assistant"
    app_version: str = "1.0.0"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    use_mock_llm: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    data_dir: Path = Path("./data")
    chroma_persist_dir: Path = Path("./data/chroma")
    bm25_persist_path: Path = Path("./data/bm25/index.json")
    upload_dir: Path = Path("./data/uploads")
    audit_db_url: str = "sqlite+aiosqlite:///./data/audit.db"

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5

    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    hybrid_alpha: float = 0.5

    faithfulness_method: Literal["lexical", "llm", "both"] = "lexical"

    eval_precision_threshold: float = 0.7

    jwt_secret: str = "dev-jwt-secret-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    default_admin_user: str = "admin"
    default_admin_password: str = "admin123"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    log_level: str = "INFO"
    log_json: bool = False

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_persist_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
