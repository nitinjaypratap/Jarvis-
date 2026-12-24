from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.personalization.profile import UserProfile
from src.safety.guardrails import Guardrails


class DeviceID(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    platform: Literal["pc", "phone", "web"]


class ContextSnapshot(BaseModel):
    device: DeviceID
    profile: UserProfile
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ContextSync(ABC):
    @abstractmethod
    def export_context(self, snapshot: ContextSnapshot) -> None:
        """Publish a profile snapshot through a future sync transport."""

    @abstractmethod
    def import_context(self) -> ContextSnapshot | None:
        """Read a profile snapshot from the configured transport."""


class LocalFileContextSync(ContextSync):
    """Atomic local-file sync stub. It performs no network operations."""

    def __init__(
        self, path: str | Path, guardrails: Guardrails | None = None
    ) -> None:
        self.path = Path(path)
        self.guardrails = guardrails or Guardrails()

    def _sanitize(self, snapshot: ContextSnapshot) -> ContextSnapshot:
        profile = snapshot.profile.model_copy(
            deep=True,
            update={
                "user_id": self.guardrails.redact_pii(snapshot.profile.user_id),
                "preferences": [
                    item.model_copy(
                        update={"value": self.guardrails.redact_pii(item.value)}
                    )
                    for item in snapshot.profile.preferences
                ],
                "active_goals": [
                    item.model_copy(
                        update={"value": self.guardrails.redact_pii(item.value)}
                    )
                    for item in snapshot.profile.active_goals
                ],
                "routine_patterns": [
                    item.model_copy(
                        update={"value": self.guardrails.redact_pii(item.value)}
                    )
                    for item in snapshot.profile.routine_patterns
                ],
                "tone_style_settings": [
                    item.model_copy(
                        update={"value": self.guardrails.redact_pii(item.value)}
                    )
                    for item in snapshot.profile.tone_style_settings
                ],
            },
        )
        device = snapshot.device.model_copy(
            update={"id": self.guardrails.redact_pii(snapshot.device.id)}
        )
        return snapshot.model_copy(update={"profile": profile, "device": device})

    def export_context(self, snapshot: ContextSnapshot) -> None:
        sanitized = self._sanitize(snapshot)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            sanitized.model_dump_json(indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def import_context(self) -> ContextSnapshot | None:
        if not self.path.exists():
            return None
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return self._sanitize(ContextSnapshot.model_validate(data))
