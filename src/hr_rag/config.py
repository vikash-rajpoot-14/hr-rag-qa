from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Export .env into os.environ so third-party SDKs (OpenAI, LiteLLM, Langfuse)
# that read their keys straight from the environment can find them.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="HR_RAG_",
        extra="ignore",
    )

    env: Literal["dev", "prod"] = "dev"

    # ---- Third-party keys: aliased to their standard names (no HR_RAG_ prefix) ----
    openai_api_key: SecretStr = Field(validation_alias="OPENAI_API_KEY")
    cohere_api_key: SecretStr | None = Field(default=None, validation_alias="COHERE_API_KEY")

    # ---- Langfuse tracing: on only when both keys are set ----
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )

    # ---- Qdrant (HR_RAG_QDRANT_URL, HR_RAG_QDRANT_COLLECTION) ----
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "hr_policies"

    # ---- Embeddings ----
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # ---- LLM ----
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    # ---- Ingestion / retrieval ----
    docs_dir: Path = Path("HR docs")
    top_k: int = 5

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def validate_prod(self) -> None:
        if self.env != "prod":
            return
        problems: list[str] = []
        if not self.tracing_enabled:
            problems.append("LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY missing: no traces in prod")
        if problems:
            raise RuntimeError("refusing to start in prod: " + "; ".join(problems))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()  # type: ignore[call-arg]  # required fields come from env
    settings.validate_prod()
    return settings
