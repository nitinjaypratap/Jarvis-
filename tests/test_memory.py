import json
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from src.config.settings import Settings
from src.core.assistant import Assistant
from src.core.llm_engine import LLMProviderError
from src.memory.context_sync import ContextSnapshot, DeviceID, LocalFileContextSync
from src.memory.factory import create_memory_store
from src.memory.store import MemoryRecord, SQLiteMemoryStore, VectorMemoryStore
from src.personalization.profile import ProfileExtractor, build_user_profile
from src.personalization.service import PersonalizationService
from src.tools.builtins import create_registry


class FixtureEmbedder:
    is_local = True

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.inputs.append(text)
        return [float(len(text)), float(text.count("coffee") + 1)]


def test_memory_is_opt_in_and_sqlite_is_default(tmp_path) -> None:
    disabled_path = tmp_path / "disabled.sqlite"
    assert (
        create_memory_store(
            Settings(memory_enabled=False, memory_db_path=disabled_path)
        )
        is None
    )
    assert not disabled_path.exists()
    store = create_memory_store(
        Settings(memory_enabled=True, memory_db_path=tmp_path / "memory.sqlite")
    )
    assert isinstance(store, SQLiteMemoryStore)
    store.close()


def test_store_redacts_pii_and_persists_confidence_and_ttl(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    record = store.remember(
        MemoryRecord(
            kind="preference",
            content="Email me at person@example.com. Use a concise tone.",
            confidence=0.93,
            ttl_seconds=3600,
        )
    )
    assert "person@example.com" not in record.content
    assert "[REDACTED_EMAIL]" in record.content
    loaded = store.list_memories()[0]
    assert loaded.confidence == 0.93
    assert loaded.expires_at is not None
    store.close()


def test_expired_records_are_purged_from_reads(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.remember(
        MemoryRecord(
            content="Temporary note",
            expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        )
    )
    assert store.list_memories() == []
    store.close()


def test_export_forget_and_delete_all(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    first = store.remember(MemoryRecord(content="I prefer tea"))
    second = store.remember(MemoryRecord(content="I walk each morning"))
    assert {item.id for item in store.export_memories()} == {first.id, second.id}
    assert store.forget(first.id)
    assert [item.id for item in store.list_memories()] == [second.id]
    assert store.delete_all_memories() == 1
    assert store.export_memories() == []
    store.close()


def test_vector_store_redacts_before_embedding_and_recalls_semantically(tmp_path) -> None:
    embedder = FixtureEmbedder()
    store = VectorMemoryStore(tmp_path / "vector.sqlite", embedder)
    record = store.remember(
        MemoryRecord(content="I prefer coffee; contact person@example.com")
    )
    assert "person@example.com" not in embedder.inputs[0]
    assert store.search("coffee plans")[0].id == record.id
    assert "person@example.com" not in embedder.inputs[1]
    store.close()


def test_local_only_vector_factory_rejects_non_local_embedding_url(tmp_path) -> None:
    with pytest.raises(ValueError, match="local endpoint"):
        create_memory_store(
            Settings(
                memory_enabled=True,
                memory_vector_enabled=True,
                local_only=True,
                memory_embedding_base_url="https://embeddings.example",
                memory_db_path=tmp_path / "memory.sqlite",
            )
        )


def test_local_only_vector_factory_uses_local_embedder(tmp_path, monkeypatch) -> None:
    class LocalEmbedder:
        def embed(self, text: str) -> list[float]:
            return [1.0]

    monkeypatch.setattr("src.memory.factory.OllamaEmbedder", LocalEmbedder)
    store = create_memory_store(
        Settings(
            memory_enabled=True,
            memory_vector_enabled=True,
            local_only=True,
            memory_embedding_provider="openai",
            memory_db_path=tmp_path / "memory.sqlite",
        )
    )
    assert isinstance(store, VectorMemoryStore)
    assert isinstance(store.embedder, LocalEmbedder)
    store.close()


def test_local_only_assistant_rejects_remote_memory_embedder(tmp_path) -> None:
    class RemoteEmbedder:
        is_local = False

        def embed(self, text: str) -> list[float]:
            raise AssertionError("remote embedder must not be called")

    store = VectorMemoryStore(tmp_path / "memory.sqlite", RemoteEmbedder())
    service = PersonalizationService(store)
    assistant = Assistant(
        Settings(local_only=True, memory_enabled=True),
        {},
        create_registry(personalization=service),
        personalization=service,
    )
    with pytest.raises(LLMProviderError, match="local memory"):
        asyncio.run(assistant.respond("s", "/remember private fact"))
    store.close()


def test_memory_enabled_environment_flag_is_explicit(monkeypatch) -> None:
    monkeypatch.setenv("JARVIS_MEMORY_ENABLED", "true")
    assert Settings().memory_enabled is True
    monkeypatch.setenv("JARVIS_MEMORY_ENABLED", "false")
    assert Settings().memory_enabled is False


def test_profile_extraction_and_structured_profile() -> None:
    entries = ProfileExtractor().extract(
        "I prefer concise answers. Every morning I plan my day. "
        "My goal is to learn Spanish. We spoke about weather."
    )
    assert {entry.kind for entry in entries} == {"preference", "routine", "goal"}
    memories = [
        MemoryRecord(kind=entry.kind, content=entry.value, confidence=entry.confidence)
        for entry in entries
    ]
    profile = build_user_profile(memories)
    assert profile.preferences
    assert profile.active_goals
    assert profile.routine_patterns
    assert profile.tone_style_settings


def test_extracted_profile_statements_are_redacted_before_persistence(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    service = PersonalizationService(store)
    memories = service.capture_durable_statements(
        "I prefer concise replies for person@example.com."
    )
    assert memories
    assert all("person@example.com" not in item.content for item in memories)
    assert "[REDACTED_EMAIL]" in memories[0].content
    store.close()


def test_profile_context_respects_character_budget_and_cites_memory(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    service = PersonalizationService(store, token_budget=64, top_k=2)
    memory = service.remember(
        "I prefer concise answers and I plan to learn a language.",
        kind="preference",
        confidence=0.9,
    )
    context = service.context("concise")
    assert len(context) <= 64 * 4
    assert memory.id in context
    store.close()


def test_memory_tools_are_registered_only_when_memory_is_enabled(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    service = PersonalizationService(store)
    names = {schema["function"]["name"] for schema in create_registry(personalization=service).schemas()}
    assert {
        "remember",
        "forget",
        "list_memories",
        "export_memories",
        "delete_all_memories",
        "plan_my_day",
        "suggest_next_action",
        "recall_context",
    } <= names
    store.close()


def test_assistant_disables_memory_tools_when_consent_is_off(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    service = PersonalizationService(store)
    assistant = Assistant(
        Settings(memory_enabled=False),
        {},
        create_registry(personalization=service),
        personalization=service,
    )
    names = {schema["function"]["name"] for schema in assistant.tools.schemas()}
    assert not names.intersection(
        {
            "remember",
            "forget",
            "list_memories",
            "export_memories",
            "delete_all_memories",
            "plan_my_day",
            "suggest_next_action",
            "recall_context",
        }
    )
    store.close()


def test_local_file_context_sync_redacts_and_round_trips(tmp_path) -> None:
    profile = build_user_profile(
        [
            MemoryRecord(
                kind="preference",
                content="Use email person@example.com only for urgent things.",
            )
        ]
    )
    device = DeviceID(id="jarvis-pc", platform="pc")
    sync = LocalFileContextSync(tmp_path / "profile.json")
    sync.export_context(ContextSnapshot(device=device, profile=profile))
    data = json.loads((tmp_path / "profile.json").read_text())
    assert "person@example.com" not in json.dumps(data)
    snapshot = sync.import_context()
    assert snapshot is not None
    assert snapshot.device.platform == "pc"
