"""On-demand microphone capture and audio playback for the voice CLI."""

from __future__ import annotations

import io
import asyncio
import select
import sys
from collections.abc import AsyncIterator, Callable
from typing import Any


def record_wav(seconds: float = 5, sample_rate: int = 16_000) -> bytes:
    if seconds <= 0 or seconds > 30:
        raise ValueError("Recording duration must be between 0 and 30 seconds")
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Voice mode requires sounddevice and soundfile.") from exc

    samples = sd.rec(
        int(seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    return buffer.getvalue()


async def play_wav(audio_chunks: list[bytes]) -> None:
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Voice mode requires sounddevice and soundfile.") from exc
    buffer = io.BytesIO(b"".join(audio_chunks))
    samples, sample_rate = sf.read(buffer, dtype="float32")

    def play_until_done_or_enter() -> None:
        sd.play(samples, sample_rate)
        try:
            while sd.get_stream().active:
                ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                if ready:
                    sys.stdin.readline()
                    sd.stop()
                    return
        finally:
            sd.stop()

    await asyncio.to_thread(play_until_done_or_enter)


async def play_pcm_stream(
    audio_chunks: AsyncIterator[bytes],
    *,
    output_stream: Any | None = None,
    interrupt_check: Callable[[], bool] | None = None,
) -> None:
    """Play mono 24 kHz signed 16-bit PCM as it arrives; Enter interrupts playback."""
    owns_stream = output_stream is None
    if owns_stream:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Voice mode requires sounddevice.") from exc
        stream = sd.RawOutputStream(
            samplerate=24_000,
            channels=1,
            dtype="int16",
            blocksize=0,
        )
    else:
        stream = output_stream
    chunks: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(maxsize=8)

    async def receive_chunks() -> None:
        try:
            async for chunk in audio_chunks:
                if chunk:
                    await chunks.put(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await chunks.put(exc)
        else:
            await chunks.put(None)

    producer = asyncio.create_task(receive_chunks())
    carry = b""
    was_interrupted = False
    try:
        stream.start()
        while True:
            interrupted = (
                interrupt_check()
                if interrupt_check is not None
                else bool(select.select([sys.stdin], [], [], 0)[0])
            )
            if interrupted:
                was_interrupted = True
                stream.stop()
                if interrupt_check is None:
                    sys.stdin.readline()
                producer.cancel()
                while not chunks.empty():
                    chunks.get_nowait()
                break

            try:
                chunk = await asyncio.wait_for(chunks.get(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            if chunk is None:
                break
            if isinstance(chunk, Exception):
                raise chunk
            data = carry + chunk
            aligned_length = len(data) - len(data) % 2
            carry = data[aligned_length:]
            if aligned_length:
                await asyncio.to_thread(stream.write, data[:aligned_length])
        if not was_interrupted:
            await producer
    finally:
        if not producer.done():
            producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
        if owns_stream:
            if not was_interrupted:
                stream.stop()
            stream.close()
