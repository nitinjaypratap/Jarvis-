from __future__ import annotations

import base64
import re
from urllib.parse import urlparse

import httpx


class VisionError(RuntimeError):
    """Raised when an image cannot be analyzed."""


class OpenAICompatibleVision:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 60,
    ) -> None:
        self.model = model
        hostname = urlparse(base_url).hostname or ""
        self.is_local = hostname.lower() in {
            "localhost",
            "127.0.0.1",
            "::1",
            "host.docker.internal",
        }
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    async def analyze(
        self,
        image: bytes,
        mime_type: str = "image/png",
        question: str = "Describe this image.",
    ) -> str:
        if not image:
            raise ValueError("Image data cannot be empty")
        if mime_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            raise ValueError("Unsupported image type")
        image_url = (
            f"data:{mime_type};base64,{base64.b64encode(image).decode('ascii')}"
        )
        try:
            response = await self._client.post(
                "chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": question},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ],
                        }
                    ],
                    "stream": False,
                },
            )
            response.raise_for_status()
            body = response.json()
            result = body["choices"][0]["message"]["content"]
            if not isinstance(result, str):
                raise ValueError("Expected text response")
            return result
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise VisionError("Vision provider could not analyze the image.") from exc

    async def close(self) -> None:
        await self._client.aclose()


def decode_image_data_url(data_url: str) -> tuple[bytes, str]:
    match = re.fullmatch(
        r"data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=]+)",
        data_url,
    )
    if not match:
        raise ValueError("Image must be a supported base64 data URL")
    try:
        raw = base64.b64decode(match.group(2), validate=True)
    except ValueError as exc:
        raise ValueError("Image data is not valid base64") from exc
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError("Image exceeds the 10 MB limit")
    return raw, match.group(1)
