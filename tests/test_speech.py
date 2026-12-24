import asyncio
import threading

from src.speech.audio_io import play_pcm_stream


class FakeOutputStream:
    def __init__(self) -> None:
        self.started = False
        self.writes: list[bytes] = []
        self.first_write = threading.Event()
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def write(self, data: bytes) -> None:
        self.writes.append(data)
        self.first_write.set()

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        pass


def test_pcm_playback_starts_before_tts_stream_finishes() -> None:
    async def exercise() -> None:
        output = FakeOutputStream()
        producer_finished = asyncio.Event()

        async def chunks():
            yield b"\x01\x00" * 100
            assert await asyncio.to_thread(output.first_write.wait, 1)
            assert not producer_finished.is_set()
            yield b"\x02\x00" * 100
            producer_finished.set()

        await play_pcm_stream(chunks(), output_stream=output, interrupt_check=lambda: False)
        assert output.started
        assert len(output.writes) == 2
        assert producer_finished.is_set()

    asyncio.run(exercise())


def test_pcm_playback_interrupt_stops_streaming() -> None:
    async def exercise() -> None:
        output = FakeOutputStream()

        async def chunks():
            yield b"\x01\x00" * 100
            await asyncio.sleep(10)

        checks = 0

        def interrupt_after_first_chunk() -> bool:
            nonlocal checks
            checks += 1
            return bool(output.writes) and checks > 1

        await play_pcm_stream(
            chunks(),
            output_stream=output,
            interrupt_check=interrupt_after_first_chunk,
        )
        assert output.stopped
        assert output.writes

    asyncio.run(exercise())
