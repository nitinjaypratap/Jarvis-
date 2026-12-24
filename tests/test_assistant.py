import asyncio
from typing import Any

from src.config.settings import Settings
from src.core.assistant import Assistant
from src.core.llm_engine import BaseLLMProvider, Completion, ToolCall
from src.tools.builtins import create_registry


class FakeProvider(BaseLLMProvider):
    def __init__(self, completions: list[Completion]) -> None:
        self.completions = completions
        self.requests: list[list[dict[str, Any]]] = []

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> Completion:
        self.requests.append(messages.copy())
        return self.completions.pop(0)

    async def stream(self, messages: list[dict[str, Any]]):
        yield "stream"


def test_assistant_calls_tool_and_keeps_short_history() -> None:
    provider = FakeProvider(
        [
            Completion(
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="calculator_tool",
                        arguments={"expression": "3 * 7"},
                    )
                ]
            ),
            Completion(content="The answer is 21."),
            Completion(content="Follow-up answer."),
        ]
    )
    assistant = Assistant(
        Settings(llm_provider="openai"), {"openai": provider}, create_registry()
    )

    async def exercise() -> None:
        assert await assistant.respond("session", "What is 3 times 7?") == "The answer is 21."
        assert provider.requests[1][-1]["role"] == "tool"
        assert await assistant.respond("session", "Follow up?") == "Follow-up answer."

    asyncio.run(exercise())
    assert provider.requests[2][1]["content"] == "What is 3 times 7?"


def test_privacy_controls_skip_history_and_force_local_provider() -> None:
    remote = FakeProvider([Completion(content="remote")])
    local = FakeProvider([Completion(content="local")])
    assistant = Assistant(
        Settings(llm_provider="openai"),
        {"openai": remote, "ollama": local},
        create_registry(),
    )

    async def exercise() -> None:
        assert await assistant.respond("s", "first turn", disable_chat_logging=True) == "remote"
        assert await assistant.respond("s", "second turn", local_only=True) == "local"

    asyncio.run(exercise())
    assert [message["role"] for message in local.requests[0]] == ["system", "user"]


def test_global_local_only_cannot_be_overridden_and_clears_session_history() -> None:
    local = FakeProvider([Completion(content="local"), Completion(content="local")])
    assistant = Assistant(
        Settings(llm_provider="openai", local_only=True),
        {"ollama": local},
        create_registry(),
    )

    async def exercise() -> None:
        await assistant.respond("s", "first turn")
        await assistant.respond("s", "second turn", local_only=False, disable_chat_logging=True)

    asyncio.run(exercise())
    assert local.requests[1][-1]["content"] == "second turn"
    assert [message["role"] for message in local.requests[1]] == ["system", "user"]


def test_external_provider_receives_redacted_user_content() -> None:
    provider = FakeProvider([Completion(content="redacted safely")])
    assistant = Assistant(
        Settings(llm_provider="openai"), {"openai": provider}, create_registry()
    )
    asyncio.run(assistant.respond("s", "Email me: person@example.com"))
    assert "person@example.com" not in provider.requests[0][-1]["content"]
