from __future__ import annotations

from src.config.settings import Settings
from src.memory.store import (
    BaseMemoryStore,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    SQLiteMemoryStore,
    VectorMemoryStore,
)
from src.safety.guardrails import Guardrails


def create_memory_store(
    settings: Settings,
    guardrails: Guardrails | None = None,
) -> BaseMemoryStore | None:
    if not settings.memory_enabled:
        return None
    if not settings.memory_vector_enabled:
        return SQLiteMemoryStore(settings.memory_db_path, guardrails)
    if settings.local_only:
        embedder = OllamaEmbedder(
            settings.memory_embedding_base_url,
            settings.memory_embedding_model,
        )
    elif settings.memory_embedding_provider == "openai":
        api_key = (
            settings.memory_embedding_api_key.get_secret_value()
            or settings.openai_api_key.get_secret_value()
        )
        if not api_key:
            raise ValueError(
                "OpenAI-compatible embeddings require JARVIS_MEMORY_EMBEDDING_API_KEY."
            )
        embedder = OpenAICompatibleEmbedder(
            settings.memory_embedding_base_url,
            settings.memory_embedding_model,
            api_key,
        )
    else:
        embedder = OllamaEmbedder(
            settings.memory_embedding_base_url,
            settings.memory_embedding_model,
        )
    return VectorMemoryStore(settings.memory_db_path, embedder, guardrails)
