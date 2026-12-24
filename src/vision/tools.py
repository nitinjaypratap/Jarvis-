from __future__ import annotations

from typing import Any

from src.tools.registry import Tool
from src.vision.image_understanding import OpenAICompatibleVision, decode_image_data_url
from src.vision.screen_capture import capture_screen


def create_image_analyzer(vision: OpenAICompatibleVision) -> Tool:
    async def analyze(arguments: dict[str, Any]) -> str:
        image, mime_type = decode_image_data_url(arguments.get("image", ""))
        return await vision.analyze(
            image,
            mime_type,
            arguments.get("question", "Describe this image."),
        )

    return Tool(
        name="image_analyzer",
        description="Analyze an explicitly supplied image data URL to answer a question.",
        parameters={
            "type": "object",
            "properties": {
                "image": {"type": "string", "description": "Base64 image data URL"},
                "question": {"type": "string"},
            },
            "required": ["image", "question"],
            "additionalProperties": False,
        },
        handler=analyze,
    )


def create_screenshot_reader(vision: OpenAICompatibleVision) -> Tool:
    async def read_screen(arguments: dict[str, Any]) -> str:
        return await vision.analyze(
            capture_screen(),
            "image/png",
            arguments.get("question", "Describe the current screen."),
        )

    return Tool(
        name="screenshot_reader",
        description=(
            "Capture and analyze the primary screen only when the user explicitly "
            "asks what is on their screen or requests a screenshot."
        ),
        parameters={
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "additionalProperties": False,
        },
        handler=read_screen,
    )
