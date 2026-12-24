from __future__ import annotations

import asyncio
import base64
import io
import re
from abc import ABC, abstractmethod

import httpx


class SpeechError(RuntimeError):
    """Raised when speech recognition or synthesis fails."""


class BaseSTTProvider(ABC):
    @abstractmethod
    async def transcribe(self, audio: bytes, filename: str = "speech.wav") -> str:
        """Convert audio bytes into text."""


class WhisperAPIProvider(BaseSTTProvider):
    def __init__(
        self, base_url: str, api_key: str, model: str, timeout_seconds: float = 120
    ) -> None:
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    async def transcribe(self, audio: bytes, filename: str = "speech.wav") -> str:
        if not audio:
            raise ValueError("Audio data cannot be empty")
        try:
            response = await self._client.post(
                "audio/transcriptions",
                data={"model": self.model},
                files={"file": (filename, audio, _audio_mime_type(filename))},
            )
            response.raise_for_status()
            text = response.json()["text"]
            if not isinstance(text, str):
                raise ValueError("Transcript was not text")
            return text
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise SpeechError("Speech transcription failed.") from exc

    async def close(self) -> None:
        await self._client.aclose()


class FasterWhisperProvider(BaseSTTProvider):
    """Optional local transcription; imports faster-whisper only when used."""

    def __init__(self, model_name: str = "base") -> None:
        self.model_name = model_name
        self._model = None

    async def transcribe(self, audio: bytes, filename: str = "speech.wav") -> str:
        del filename
        try:
            return await asyncio.to_thread(self._transcribe_sync, audio)
        except ImportError as exc:
            raise SpeechError(
                "Local Whisper requires the optional faster-whisper package."
            ) from exc
        except Exception as exc:
            if isinstance(exc, SpeechError):
                raise
            raise SpeechError("Local Whisper transcription failed.") from exc

    def _transcribe_sync(self, audio: bytes) -> str:
        import numpy as np
        import soundfile as sf
        from faster_whisper import WhisperModel

        if self._model is None:
            self._model = WhisperModel(self.model_name, device="auto", compute_type="auto")
        samples, sample_rate = sf.read(io.BytesIO(audio), dtype="float32")
        segments, _ = self._model.transcribe(np.asarray(samples), beam_size=5)
        return " ".join(segment.text.strip() for segment in segments).strip()


def decode_audio_data_url(data_url: str) -> tuple[bytes, str]:
    match = re.fullmatch(
        r"data:audio/(wav|mpeg|mp4|webm|ogg);base64,([A-Za-z0-9+/=]+)",
        data_url,
    )
    if not match:
        raise ValueError("Audio must be a supported base64 data URL")
    try:
        audio = base64.b64decode(match.group(2), validate=True)
    except ValueError as exc:
        raise ValueError("Audio data is not valid base64") from exc
    if not audio or len(audio) > 20 * 1024 * 1024:
        raise ValueError("Audio must be under 20 MB")
    extension = {"mpeg": "mp3", "mp4": "m4a"}.get(match.group(1), match.group(1))
    return audio, f"speech.{extension}"


def _audio_mime_type(filename: str) -> str:
    extension = filename.rsplit(".", 1)[-1].lower()
    return {
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "webm": "audio/webm",
        "ogg": "audio/ogg",
    }.get(extension, "audio/wav")
