"""FastAPI interface for Jarvis chat."""

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated

from src.config.settings import Settings
from src.core.assistant import Assistant
from src.core.llm_engine import BaseLLMProvider, LLMProviderError, build_provider
from src.safety.guardrails import GuardrailViolation
from src.tools.builtins import create_registry
from src.vision.image_understanding import OpenAICompatibleVision
from src.speech.stt import (
    BaseSTTProvider,
    FasterWhisperProvider,
    SpeechError,
    WhisperAPIProvider,
    decode_audio_data_url,
)
from src.memory.factory import create_memory_store
from src.personalization.service import PersonalizationService


class ChatRequest(BaseModel):
    message: str = Field(default="", max_length=20_000)
    session_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    local_only: bool | None = None
    disable_chat_logging: bool | None = None
    images: list[Annotated[str, StringConstraints(max_length=14_000_000)]] = Field(
        default_factory=list, max_length=4
    )
    audio: str | None = Field(default=None, max_length=28_000_000)


class ChatResponse(BaseModel):
    session_id: str
    response: str


def create_app(settings: Settings | None = None) -> FastAPI:
    configuration = settings or Settings()
    vision = OpenAICompatibleVision(
        configuration.vision_base_url,
        configuration.vision_model,
        configuration.vision_api_key.get_secret_value()
        or configuration.openai_api_key.get_secret_value(),
        configuration.llm_timeout_seconds,
    )
    if configuration.local_only and not vision.is_local:
        vision = None
    remote_stt = WhisperAPIProvider(
        configuration.speech_base_url,
        configuration.speech_api_key.get_secret_value()
        or configuration.openai_api_key.get_secret_value(),
        configuration.stt_model,
    )
    memory_store = create_memory_store(configuration)
    personalization = (
        PersonalizationService(
            memory_store,
            top_k=configuration.memory_top_k,
            token_budget=configuration.memory_context_token_budget,
        )
        if memory_store is not None
        else None
    )
    providers: dict[str, BaseLLMProvider] = {}
    provider_names = {"ollama"} if configuration.local_only else {"openai", "ollama"}
    for provider_name in provider_names:
        providers[provider_name] = build_provider(
            provider_name,
            openai_base_url=configuration.openai_base_url,
            openai_model=configuration.openai_model,
            openai_api_key=configuration.openai_api_key.get_secret_value(),
            ollama_base_url=configuration.ollama_base_url,
            ollama_model=configuration.ollama_model,
            timeout_seconds=configuration.llm_timeout_seconds,
            max_retries=configuration.llm_max_retries,
        )
    assistant = Assistant(
        configuration,
        providers,
        create_registry(vision=vision, personalization=personalization),
        vision=vision,
        personalization=personalization,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        for provider in providers.values():
            await provider.close()
        if vision is not None:
            await vision.close()
        await remote_stt.close()
        if personalization is not None:
            personalization.close()

    app = FastAPI(title="Jarvis", version="0.1.0", lifespan=lifespan)
    app.state.assistant = assistant

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        try:
            message = request.message.strip()
            if request.audio:
                audio_data, filename = decode_audio_data_url(request.audio)
                use_local = configuration.local_only or request.local_only is True
                stt: BaseSTTProvider = (
                    FasterWhisperProvider(configuration.local_whisper_model)
                    if use_local
                    else remote_stt
                )
                transcript = await stt.transcribe(audio_data, filename)
                message = f"{message}\n\n{transcript}".strip()
            if not message:
                raise ValueError("Provide text or audio input.")
            response = await assistant.respond(
                request.session_id,
                message,
                local_only=request.local_only,
                disable_chat_logging=request.disable_chat_logging,
                images=request.images,
            )
        except GuardrailViolation as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except SpeechError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ChatResponse(session_id=request.session_id, response=response)

    return app


app = create_app()
