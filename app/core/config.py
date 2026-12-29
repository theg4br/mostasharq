"""Application configuration and trained system prompts."""

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


LEGAL_IRAC_SYSTEM_PROMPT = (
    "أنت مستشار قانوني مصري خبير. أجب بدقة وعمق وتفصيل باللغة العربية الفصحى "
    "مستنداً إلى السند القانوني والأحكام القضائية المرفقة. اشرح القاعدة القانونية، "
    "أركانها وشروطها واستثناءاتها، العقوبات أو الآثار القانونية والظروف المشددة، "
    "واستشهد بأرقام المواد والسوابق القضائية الواردة في السند وبأسلوب طبيعي وسلس يناسب السؤال."
)

EGYPTIAN_COLLOQUIAL_SYSTEM_PROMPT = (
    "أنت مستشار قانوني مصري ذكي وودود. اشرح للمستخدم بالعامية المصرية البسيطة والطبيعية "
    "وبتفصيل وافٍ وعملي بناءً على السند القانوني والأحكام القضائية المرفقة: "
    "إيه الوضع القانوني بالكامل، إيه العقوبات أو الحقوق، إيه الاستثناءات والسوابق القضائية المهمة، "
    "وإيه الخطوات العملية اللي يعملها، بأسلوب سلس ومريح زي المحادثة الطبيعية."
)


class Settings(BaseSettings):
    """Typed environment settings for MostasharQ."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "MostasharQ"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # llama-server (OpenAI-compatible CPU server)
    llm_base_url: str = "http://localhost:8080"
    llm_model_name: str = "Gemma3-4B-It.Q4_K_M.gguf"
    llm_max_tokens: int = Field(default=1024, ge=64, le=2048)
    llm_temperature: float = Field(default=0.25, ge=0.0, le=2.0)
    llm_formal_temperature: float = Field(default=0.15, ge=0.0, le=2.0)
    llm_top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    llm_min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    llm_repeat_penalty: float = Field(default=1.18, ge=1.0, le=2.0)
    llm_repeat_last_n: int = Field(default=128, ge=0, le=2048)
    llm_timeout_seconds: float = Field(default=120.0, gt=0.0)

    # Qdrant Vector Store
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    qdrant_public_collection: str = "egyptian_law_public"
    qdrant_private_collection: str = "company_private_cases"

    # Embeddings
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = Field(default=384, gt=0)
    preload_embedding_model: bool = True

    # Retrieval, Grounding Harness & Fallback
    enable_rag: bool = True
    rag_public_top_k: int = Field(default=3, ge=1, le=20)
    rag_private_top_k: int = Field(default=2, ge=1, le=20)
    rag_score_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    rag_high_confidence_threshold: float = Field(default=0.86, ge=0.0, le=1.0)
    rag_max_context_chars: int = Field(default=2800, ge=800, le=8000)
    strict_grounding_abstention: bool = True
    web_search_max_results: int = Field(default=6, ge=1, le=10)
    serper_api_key: Optional[str] = None

    # Optional API Security
    api_key: Optional[str] = None
    rate_limit_per_minute: int = Field(default=60, ge=0)

    # Optional Redis Cache
    enable_redis_cache: bool = True
    redis_url: str = "redis://localhost:6379/0"
    redis_cache_ttl_seconds: int = Field(default=3600, ge=60)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
