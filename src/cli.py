"""Interactive terminal interface for Jarvis."""

import asyncio
import argparse
from uuid import uuid4

from src.config.settings import Settings
from src.core.assistant import Assistant
from src.core.llm_engine import LLMProviderError, build_provider
from src.safety.guardrails import GuardrailViolation
from src.tools.builtins import create_registry
from src.speech.audio_io import play_pcm_stream, play_wav, record_wav
from src.speech.stt import FasterWhisperProvider, WhisperAPIProvider
from src.speech.tts import LocalPyttsx3TTSProvider, OpenAITTSProvider
from src.vision.image_understanding import OpenAICompatibleVision
from src.memory.factory import create_memory_store
from src.personalization.service import PersonalizationService


async def run(voice_mode: bool = False) -> None:
    settings = Settings()
    provider_name = "ollama" if settings.local_only else settings.llm_provider
    provider = build_provider(
        provider_name,
        openai_base_url=settings.openai_base_url,
        openai_model=settings.openai_model,
        openai_api_key=settings.openai_api_key.get_secret_value(),
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    vision = OpenAICompatibleVision(
        settings.vision_base_url,
        settings.vision_model,
        settings.vision_api_key.get_secret_value()
        or settings.openai_api_key.get_secret_value(),
        settings.llm_timeout_seconds,
    )
    if settings.local_only and not vision.is_local:
        vision = None
    memory_store = create_memory_store(settings)
    personalization = (
        PersonalizationService(
            memory_store,
            top_k=settings.memory_top_k,
            token_budget=settings.memory_context_token_budget,
        )
        if memory_store is not None
        else None
    )
    assistant = Assistant(
        settings,
        {provider_name: provider},
        create_registry(vision=vision, personalization=personalization),
        vision=vision,
        personalization=personalization,
    )
    session_id = str(uuid4())
    if voice_mode:
        stt = (
            FasterWhisperProvider(settings.local_whisper_model)
            if settings.local_only
            else WhisperAPIProvider(
                settings.speech_base_url,
                settings.speech_api_key.get_secret_value()
                or settings.openai_api_key.get_secret_value(),
                settings.stt_model,
            )
        )
        tts = (
            LocalPyttsx3TTSProvider()
            if settings.local_only
            else OpenAITTSProvider(
                settings.speech_base_url,
                settings.speech_api_key.get_secret_value()
                or settings.openai_api_key.get_secret_value(),
                settings.tts_model,
                settings.tts_voice,
            )
        )
        print(
            "Voice chat ready. Press Enter to record a 5-second turn; "
            "press Enter during playback to interrupt, or type 'exit' to quit."
        )
    else:
        stt = tts = None
        print("Jarvis ready. Type 'exit' to quit.")
    try:
        while True:
            try:
                if voice_mode:
                    command = input("Voice (Enter to record): ").strip()
                    if command.lower() in {"exit", "quit"}:
                        break
                    print("Listening for 5 seconds...")
                    message = await stt.transcribe(await asyncio.to_thread(record_wav, 5))
                    print(f"You: {message}")
                else:
                    message = input("You: ").strip()
            except EOFError:
                break
            if not voice_mode and message.lower() in {"exit", "quit"}:
                break
            if not message:
                continue
            try:
                answer = await assistant.respond(session_id, message)
                print(f"Jarvis: {answer}")
                if voice_mode:
                    audio_stream = tts.stream_speech(answer)
                    if isinstance(tts, OpenAITTSProvider):
                        await play_pcm_stream(audio_stream)
                    else:
                        await play_wav([chunk async for chunk in audio_stream])
            except GuardrailViolation as exc:
                print(f"Jarvis: {exc}")
            except LLMProviderError as exc:
                print(f"Jarvis: The language model is unavailable ({exc}).")
            except RuntimeError as exc:
                print(f"Jarvis: Voice feature unavailable ({exc}).")
    finally:
        await provider.close()
        if vision is not None:
            await vision.close()
        if isinstance(tts, OpenAITTSProvider):
            await tts.close()
        if isinstance(stt, WhisperAPIProvider):
            await stt.close()
        if personalization is not None:
            personalization.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jarvis interactive client")
    parser.add_argument("--voice", action="store_true", help="Enable push-to-talk voice chat")
    asyncio.run(run(voice_mode=parser.parse_args().voice))
