from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from src.safety.guardrails import Guardrails

MemoryKind = Literal["summary", "fact", "preference", "routine", "goal"]


class MemoryRecord(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    user_id: str = "default"
    kind: MemoryKind = "fact"
    content: str = Field(min_length=1, max_length=1000)
    confidence: float = Field(default=0.8, ge=0, le=1)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    expires_at: datetime | None = None
    ttl_seconds: int | None = Field(default=None, gt=0, le=31_536_000)
    source: str = Field(default="user", max_length=64)

    @field_validator("created_at", "expires_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class BaseMemoryStore(ABC):
    @abstractmethod
    def remember(self, memory: MemoryRecord) -> MemoryRecord:
        """Persist a single redacted memory."""

    @abstractmethod
    def search(
        self, query: str, user_id: str = "default", limit: int = 5
    ) -> list[MemoryRecord]:
        """Return relevant, unexpired memories."""

    @abstractmethod
    def list_memories(self, user_id: str = "default") -> list[MemoryRecord]:
        """List unexpired memories."""

    @abstractmethod
    def forget(self, memory_id: str, user_id: str = "default") -> bool:
        """Delete one memory, returning whether it existed."""

    @abstractmethod
    def export_memories(self, user_id: str = "default") -> list[MemoryRecord]:
        """Export the user's unexpired memories."""

    @abstractmethod
    def delete_all_memories(self, user_id: str = "default") -> int:
        """Delete all memories for the user and return the count."""


class SQLiteMemoryStore(BaseMemoryStore):
    """Local SQLite persistence; every record is redacted before insert."""

    def __init__(
        self,
        path: str | Path = "data/jarvis_memory.sqlite3",
        guardrails: Guardrails | None = None,
    ) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.guardrails = guardrails or Guardrails()
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT,
                source TEXT NOT NULL,
                embedding TEXT
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id)"
        )
        self._connection.commit()

    def _redact(self, memory: MemoryRecord) -> MemoryRecord:
        content = " ".join(self.guardrails.redact_pii(memory.content).split())
        if not content:
            raise ValueError("Memory content is empty after redaction.")
        return memory.model_copy(
            update={
                "user_id": self.guardrails.redact_pii(memory.user_id),
                "content": content,
                "source": self.guardrails.redact_pii(memory.source),
            }
        )

    def _user_key(self, user_id: str) -> str:
        return self.guardrails.redact_pii(user_id)

    def remember(self, memory: MemoryRecord) -> MemoryRecord:
        sanitized = self._redact(memory)
        if sanitized.ttl_seconds is not None and sanitized.expires_at is None:
            sanitized = sanitized.model_copy(
                update={
                    "expires_at": datetime.now(timezone.utc)
                    + timedelta(seconds=sanitized.ttl_seconds)
                }
            )
        self._insert(sanitized)
        return sanitized

    def _insert(
        self, memory: MemoryRecord, embedding: list[float] | None = None
    ) -> None:
        clean = self._redact(memory)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO memories
                (id, user_id, kind, content, confidence, created_at, expires_at, source, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean.id,
                    clean.user_id,
                    clean.kind,
                    clean.content,
                    clean.confidence,
                    clean.created_at.isoformat(),
                    clean.expires_at.isoformat() if clean.expires_at else None,
                    clean.source,
                    json.dumps(embedding) if embedding is not None else None,
                ),
            )

    def _purge_expired(self, user_id: str) -> None:
        user_id = self._user_key(user_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM memories WHERE user_id = ? AND expires_at IS NOT NULL AND expires_at <= ?",
                (user_id, now),
            )

    def _records(self, user_id: str) -> list[MemoryRecord]:
        user_id = self._user_key(user_id)
        self._purge_expired(user_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memories WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        return [self._record(row) for row in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            kind=row["kind"],
            content=row["content"],
            confidence=row["confidence"],
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=(
                datetime.fromisoformat(row["expires_at"])
                if row["expires_at"]
                else None
            ),
            source=row["source"],
        )

    def list_memories(self, user_id: str = "default") -> list[MemoryRecord]:
        return sorted(
            self._records(user_id), key=lambda item: item.created_at, reverse=True
        )

    def search(
        self, query: str, user_id: str = "default", limit: int = 5
    ) -> list[MemoryRecord]:
        query_words = set(re.findall(r"\w+", query.lower()))
        memories = self._records(user_id)
        ranked = sorted(
            memories,
            key=lambda item: (
                len(query_words & set(re.findall(r"\w+", item.content.lower()))),
                item.confidence,
                item.created_at,
            ),
            reverse=True,
        )
        return ranked[: max(0, limit)]

    def forget(self, memory_id: str, user_id: str = "default") -> bool:
        user_id = self._user_key(user_id)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            )
            return cursor.rowcount > 0

    def export_memories(self, user_id: str = "default") -> list[MemoryRecord]:
        return self.list_memories(user_id)

    def delete_all_memories(self, user_id: str = "default") -> int:
        user_id = self._user_key(user_id)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM memories WHERE user_id = ?", (user_id,)
            )
            return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class BaseEmbedder(ABC):
    is_local = False

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Create a vector for already-redacted text."""


class OllamaEmbedder(BaseEmbedder):
    is_local = True

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
    ) -> None:
        from urllib.parse import urlparse

        hostname = (urlparse(base_url).hostname or "").lower()
        if hostname not in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}:
            raise ValueError("Ollama embeddings must use a local endpoint.")
        import httpx

        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=60)

    def embed(self, text: str) -> list[float]:
        response = self._client.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": text},
        )
        response.raise_for_status()
        data = response.json()
        vectors = data.get("embeddings")
        if not vectors and data.get("embedding"):
            vectors = [data["embedding"]]
        if not vectors or not isinstance(vectors[0], list):
            raise RuntimeError("Ollama returned no embedding.")
        return [float(value) for value in vectors[0]]

    def close(self) -> None:
        self._client.close()


class OpenAICompatibleEmbedder(BaseEmbedder):
    is_local = False

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
    ) -> None:
        import httpx

        self.model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=60,
        )

    def embed(self, text: str) -> list[float]:
        response = self._client.post(
            "embeddings", json={"model": self.model, "input": text}
        )
        response.raise_for_status()
        vector = response.json()["data"][0]["embedding"]
        return [float(value) for value in vector]

    def close(self) -> None:
        self._client.close()


class VectorMemoryStore(SQLiteMemoryStore):
    """SQLite persistence plus embedding-based cosine-similarity recall."""

    def __init__(
        self,
        path: str | Path,
        embedder: BaseEmbedder,
        guardrails: Guardrails | None = None,
    ) -> None:
        super().__init__(path, guardrails)
        self.embedder = embedder

    def remember(self, memory: MemoryRecord) -> MemoryRecord:
        sanitized = self._redact(memory)
        if sanitized.ttl_seconds is not None and sanitized.expires_at is None:
            sanitized = sanitized.model_copy(
                update={
                    "expires_at": datetime.now(timezone.utc)
                    + timedelta(seconds=sanitized.ttl_seconds)
                }
            )
        vector = self.embedder.embed(sanitized.content)
        self._insert(sanitized, vector)
        return sanitized

    def search(
        self, query: str, user_id: str = "default", limit: int = 5
    ) -> list[MemoryRecord]:
        safe_query = self.guardrails.redact_pii(query)
        query_vector = self.embedder.embed(safe_query)
        user_id = self._user_key(user_id)
        self._purge_expired(user_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memories WHERE user_id = ? AND embedding IS NOT NULL",
                (user_id,),
            ).fetchall()
        scored: list[tuple[float, MemoryRecord]] = []
        for row in rows:
            vector = json.loads(row["embedding"])
            score = self._cosine(query_vector, vector)
            scored.append((score, self._record(row)))
        scored.sort(key=lambda result: result[0], reverse=True)
        return [record for _, record in scored[: max(0, limit)]]

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if len(left) != len(right):
            return 0.0
        denominator = math.sqrt(sum(x * x for x in left)) * math.sqrt(
            sum(x * x for x in right)
        )
        if not denominator:
            return 0.0
        return sum(x * y for x, y in zip(left, right)) / denominator
