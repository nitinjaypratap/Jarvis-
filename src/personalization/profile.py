from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.memory.store import MemoryRecord


ProfileKind = Literal["preference", "routine", "goal"]


class ProfileEntry(BaseModel):
    kind: ProfileKind
    value: str = Field(min_length=1, max_length=1000)
    confidence: float = Field(default=0.8, ge=0, le=1)
    memory_id: str | None = None


class UserProfile(BaseModel):
    user_id: str = "default"
    preferences: list[ProfileEntry] = Field(default_factory=list)
    active_goals: list[ProfileEntry] = Field(default_factory=list)
    routine_patterns: list[ProfileEntry] = Field(default_factory=list)
    tone_style_settings: list[ProfileEntry] = Field(default_factory=list)


class ProfileExtractor:
    """Conservative extraction of explicit first-person durable statements."""

    _patterns: tuple[tuple[ProfileKind, re.Pattern[str]], ...] = (
        (
            "preference",
            re.compile(
                r"\b(i prefer|i like|i love|i dislike|i don't like|i do not like)\s+"
                r"([^.!?\n]{2,300})",
                re.I,
            ),
        ),
        (
            "routine",
            re.compile(
                r"\b(i usually|i typically|every morning|every evening|every weekday|"
                r"every weekend|each morning|each evening)\s+([^.!?\n]{2,300})",
                re.I,
            ),
        ),
        (
            "goal",
            re.compile(
                r"\b(my goal is|i'm trying to|i am trying to|i plan to)\s+"
                r"([^.!?\n]{2,300})",
                re.I,
            ),
        ),
    )

    def extract(self, text: str) -> list[ProfileEntry]:
        candidates: list[ProfileEntry] = []
        seen: set[tuple[str, str]] = set()
        for kind, pattern in self._patterns:
            for match in pattern.finditer(text):
                value = f"{match.group(1)} {match.group(2)}".strip()
                key = (kind, value.casefold())
                if key not in seen:
                    candidates.append(
                        ProfileEntry(kind=kind, value=value, confidence=0.75)
                    )
                    seen.add(key)
        return candidates


def build_user_profile(
    memories: list[MemoryRecord], user_id: str = "default"
) -> UserProfile:
    profile = UserProfile(user_id=user_id)
    targets = {
        "preference": profile.preferences,
        "routine": profile.routine_patterns,
        "goal": profile.active_goals,
    }
    for memory in memories:
        target = targets.get(memory.kind)
        if target is None:
            continue
        entry = ProfileEntry(
            kind=memory.kind,
            value=memory.content,
            confidence=memory.confidence,
            memory_id=memory.id,
        )
        target.append(entry)
        if memory.kind == "preference" and re.search(
            r"\b(tone|style|concise|detailed|formal|casual)\b",
            memory.content,
            re.I,
        ):
            profile.tone_style_settings.append(entry)
    return profile
