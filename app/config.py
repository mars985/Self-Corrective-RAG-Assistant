"""App settings, loaded from .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Key for the provider at openai_base_url (OpenAI when blank)
    openai_api_key: str = ""
    tavily_api_key: str = ""

    # Any OpenAI-compatible endpoint, e.g. Gemini's
    openai_base_url: str = ""

    # Models
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.0
    # "function_calling" for non-OpenAI providers
    structured_output_method: str = "json_schema"

    # Rate limits (defaults suit a paid OpenAI account)
    max_concurrent_llm_calls: int = 5
    api_max_retries: int = 2
    embedding_batch_size: int = 1000
    embedding_texts_per_minute: int = 0  # 0 = unlimited

    # Retrieval
    top_k: int = 5
    max_retries: int = 2
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Feature flags
    enable_grounding_check: bool = True
    enable_web_search: bool = True

    # Paths
    chroma_dir: Path = ROOT / "data" / "chroma"
    corpus_dir: Path = ROOT / "data" / "corpus"
    feedback_db: Path = ROOT / "data" / "feedback.db"
    collection_name: str = "tech_docs"

    @property
    def web_search_available(self) -> bool:
        """Web search needs both the flag and a key."""
        return self.enable_web_search and bool(self.tavily_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
