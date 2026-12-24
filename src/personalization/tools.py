from __future__ import annotations

from typing import Any

from src.personalization.service import PersonalizationService
from src.tools.registry import Tool


def create_personalization_tools(
    service: PersonalizationService,
) -> list[Tool]:
    def remember(arguments: dict[str, Any]) -> dict[str, Any]:
        record = service.remember(
            arguments["content"],
            kind=arguments.get("kind", "fact"),
            confidence=arguments.get("confidence", 0.8),
            ttl_seconds=arguments.get("ttl_seconds"),
            source="tool",
        )
        return {
            "memory_id": record.id,
            "kind": record.kind,
            "content": record.content,
            "confidence": record.confidence,
            "expires_at": record.expires_at.isoformat() if record.expires_at else None,
        }

    def forget(arguments: dict[str, Any]) -> dict[str, Any]:
        removed = service.store.forget(arguments["memory_id"])
        return {"deleted": removed, "memory_id": arguments["memory_id"]}

    def list_memories(_: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            record.model_dump(mode="json")
            for record in service.store.list_memories()
        ]

    def export_memories(_: dict[str, Any]) -> str:
        return service.export_json()

    def delete_all(_: dict[str, Any]) -> dict[str, int]:
        return {"deleted_count": service.store.delete_all_memories()}

    def recall_context(arguments: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "memory_id": record.id,
                "kind": record.kind,
                "content": record.content,
                "confidence": record.confidence,
            }
            for record in service.recall(arguments["query"])
        ]

    def plan_my_day(_: dict[str, Any]) -> dict[str, Any]:
        profile = service.profile()
        items = [*profile.routine_patterns, *profile.active_goals]
        if not items:
            return {"plan": [], "message": "No stored routines or goals to plan around."}
        plan = [
            {
                "step": f"Make time for: {entry.value}",
                "memory_ids": [entry.memory_id],
                "confidence": entry.confidence,
            }
            for entry in items[:6]
        ]
        return {"plan": plan, "basis": "Stored routines and goals"}

    def suggest_next_action(_: dict[str, Any]) -> dict[str, Any]:
        profile = service.profile()
        candidates = [*profile.active_goals, *profile.routine_patterns]
        if not candidates:
            return {
                "suggestion": None,
                "message": "Tell Jarvis a goal or routine to get a grounded suggestion.",
                "memory_ids": [],
            }
        selected = max(candidates, key=lambda entry: entry.confidence)
        return {
            "suggestion": f"A useful next step is to make progress on: {selected.value}",
            "memory_ids": [selected.memory_id],
            "confidence": selected.confidence,
        }

    return [
        Tool(
            name="remember",
            description="Store one redacted, user-approved fact, preference, routine, or goal.",
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["summary", "fact", "preference", "routine", "goal"],
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "ttl_seconds": {"type": "integer", "minimum": 1},
                },
                "required": ["content"],
                "additionalProperties": False,
            },
            handler=remember,
        ),
        Tool(
            name="forget",
            description="Delete one stored memory by its ID.",
            parameters={
                "type": "object",
                "properties": {"memory_id": {"type": "string"}},
                "required": ["memory_id"],
                "additionalProperties": False,
            },
            handler=forget,
        ),
        Tool(
            name="list_memories",
            description="List the user's unexpired memories.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=list_memories,
        ),
        Tool(
            name="export_memories",
            description="Export the user's unexpired memories as JSON.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=export_memories,
        ),
        Tool(
            name="delete_all_memories",
            description="Delete all memories only after the user clearly asks to clear all memory.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=delete_all,
        ),
        Tool(
            name="recall_context",
            description="Recall relevant stored context and cite memory IDs.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=recall_context,
        ),
        Tool(
            name="plan_my_day",
            description="Create a lightweight day plan grounded in stored routines/goals; cite memory IDs.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=plan_my_day,
        ),
        Tool(
            name="suggest_next_action",
            description="Suggest a next action grounded in a stored goal or routine and cite its memory ID.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=suggest_next_action,
        ),
    ]
