from typing import Literal
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    llm_provider: Literal["openai", "ollama"] = "openai"
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1"
    vision_base_url: str = "https://api.openai.com/v1"
    vision_api_key: SecretStr = SecretStr("")
    vision_model: str = "gpt-4o-mini"
    speech_base_url: str = "https://api.openai.com/v1"
    speech_api_key: SecretStr = SecretStr("")
    stt_model: str = "whisper-1"
    local_whisper_model: str = "base"
    tts_model: str = "tts-1"
    tts_voice: str = "nova"
    memory_enabled: bool = Field(
        default=False, validation_alias="JARVIS_MEMORY_ENABLED"
    )
    memory_db_path: Path = Field(
        default=Path("data/jarvis_memory.sqlite3"),
        validation_alias="JARVIS_MEMORY_DB",
    )
    memory_vector_enabled: bool = Field(
        default=False, validation_alias="JARVIS_MEMORY_VECTOR_ENABLED"
    )
    memory_embedding_provider: Literal["ollama", "openai"] = Field(
        default="ollama", validation_alias="JARVIS_MEMORY_EMBEDDING_PROVIDER"
    )
    memory_embedding_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias="JARVIS_MEMORY_EMBEDDING_BASE_URL",
    )
    memory_embedding_model: str = Field(
        default="nomic-embed-text",
        validation_alias="JARVIS_MEMORY_EMBEDDING_MODEL",
    )
    memory_embedding_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias="JARVIS_MEMORY_EMBEDDING_API_KEY"
    )
    memory_top_k: int = Field(default=5, ge=1, le=20)
    memory_context_token_budget: int = Field(default=800, ge=64, le=4000)
    local_only: bool = False
    disable_chat_logging: bool = False
    max_history_messages: int = Field(default=20, ge=2, le=200)
    llm_timeout_seconds: float = Field(default=60, gt=0, le=600)
    llm_max_retries: int = Field(default=2, ge=0, le=8)
