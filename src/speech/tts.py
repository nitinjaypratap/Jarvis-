from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
import tempfile

import httpx

from src.speech.stt import SpeechError


class BaseTTSProvider(ABC):
    @abstractmethod
    def stream_speech(self, text: str) -> AsyncIterator[bytes]:
        """Yield encoded audio data as it arrives from the provider."""


class OpenAITTSProvider(BaseTTSProvider):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "tts-1",
        voice: str = "nova",
        timeout_seconds: float = 120,
    ) -> None:
        self.model = model
        self.voice = voice
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    async def stream_speech(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        try:
            async with self._client.stream(
                "POST",
                "audio/speech",
                json={
                    "model": self.model,
                    "voice": self.voice,
                    "input": text,
                    "response_format": "pcm",
                },
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    if chunk:
                        yield chunk
        except httpx.HTTPError as exc:
            raise SpeechError("Text-to-speech request failed.") from exc

    async def close(self) -> None:
        await self._client.aclose()


class LocalPyttsx3TTSProvider(BaseTTSProvider):
    """Optional offline TTS backend (synthesizes a WAV before yielding it)."""

    def __init__(self) -> None:
        pass

    async def stream_speech(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        try:
            data = await asyncio.to_thread(self._synthesize, text)
        except ImportError as exc:
            raise SpeechError("Local TTS requires the optional pyttsx3 package.") from exc
        yield data

    @staticmethod
    def _synthesize(text: str) -> bytes:
        import pyttsx3

        engine = pyttsx3.init()
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
            engine.save_to_file(text, audio_file.name)
            engine.runAndWait()
            with open(audio_file.name, "rb") as generated:
                return generated.read()
