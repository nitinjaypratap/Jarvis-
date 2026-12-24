import asyncio
import base64
from typing import Any

import pytest

from src.config.settings import Settings
from src.core.assistant import Assistant
from src.core.llm_engine import BaseLLMProvider, Completion, ToolCall
from src.speech.stt import decode_audio_data_url
from src.tools.builtins import create_registry
from src.vision.image_understanding import decode_image_data_url
from src.tools.registry import Tool


class FakeProvider(BaseLLMProvider):
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> Completion:
        self.messages = messages
        return Completion(content="I see a sample image.")

    async def stream(self, messages: list[dict[str, Any]]):
        yield "stream"


class FakeVision:
    is_local = True

    async def analyze(
        self, image: bytes, mime_type: str, question: str
    ) -> str:
        assert image == b"image"
        assert mime_type == "image/png"
        assert "What is shown?" in question
        return "A sample object."


def test_image_data_url_is_validated_and_decoded() -> None:
    data_url = "data:image/png;base64," + base64.b64encode(b"image").decode()
    assert decode_image_data_url(data_url) == (b"image", "image/png")
    with pytest.raises(ValueError):
        decode_image_data_url("data:text/plain;base64,SGVsbG8=")


def test_audio_data_url_is_validated_and_decoded() -> None:
    data_url = "data:audio/wav;base64," + base64.b64encode(b"wav").decode()
    assert decode_audio_data_url(data_url) == (b"wav", "speech.wav")
    with pytest.raises(ValueError):
        decode_audio_data_url("not-a-data-url")


def test_vision_enabled_registry_exposes_both_multimodal_tools() -> None:
    names = {
        schema["function"]["name"]
        for schema in create_registry(vision=FakeVision()).schemas()
    }
    assert {"image_analyzer", "screenshot_reader"} <= names


def test_assistant_combines_text_and_image_analysis_without_history_image_bytes() -> None:
    provider = FakeProvider()
    assistant = Assistant(
        Settings(llm_provider="openai"),
        {"openai": provider},
        create_registry(),
        vision=FakeVision(),
    )
    image = "data:image/png;base64," + base64.b64encode(b"image").decode()

    async def exercise() -> str:
        return await assistant.respond(
            "session",
            "What is shown?",
            images=[image],
        )

    assert asyncio.run(exercise()) == "I see a sample image."
    user_turn = provider.messages[-1]["content"]
    assert "What is shown?" in user_turn
    assert "A sample object." in user_turn
    assert "base64" not in user_turn
    assert assistant._sessions["session"][0]["role"] == "user"
    assert "base64" not in assistant._sessions["session"][0]["content"]


def test_global_local_only_rejects_remote_vision_before_provider_call() -> None:
    provider = FakeProvider()

    class RemoteVision(FakeVision):
        is_local = False

    assistant = Assistant(
        Settings(llm_provider="openai", local_only=True),
        {"ollama": provider},
        create_registry(),
        vision=RemoteVision(),
    )
    image = "data:image/png;base64," + base64.b64encode(b"image").decode()
    with pytest.raises(RuntimeError, match="local vision endpoint"):
        asyncio.run(assistant.respond("s", "Describe this", images=[image]))


def test_screenshot_tool_is_not_run_without_explicit_screen_request() -> None:
    invoked = False

    def fake_screenshot(_: dict[str, Any]) -> str:
        nonlocal invoked
        invoked = True
        return "screen"

    registry = create_registry()
    registry.register(
        Tool(
            name="screenshot_reader",
            description="Read the screen",
            parameters={"type": "object", "properties": {}},
            handler=fake_screenshot,
        )
    )

    class ScreenshotCallProvider(FakeProvider):
        async def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
        ) -> Completion:
            if not self.messages:
                self.messages = messages
                return Completion(
                    tool_calls=[
                        ToolCall(
                            id="screen-call",
                            name="screenshot_reader",
                            arguments={},
                        )
                    ]
                )
            return Completion(content="The screen was not captured.")

    provider = ScreenshotCallProvider()
    assistant = Assistant(
        Settings(llm_provider="openai"),
        {"openai": provider},
        registry,
        vision=FakeVision(),
    )
    assert (
        asyncio.run(assistant.respond("session", "Tell me a joke"))
        == "The screen was not captured."
    )
    assert not invoked
