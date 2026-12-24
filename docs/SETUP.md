# Local setup

Requirements: Python 3.11+, plus either a hosted OpenAI-compatible API key or a local Ollama server. Voice mode also requires working microphone and playback devices.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env` for hosted text inference. Configure `VISION_API_KEY`/`VISION_BASE_URL` for vision and `SPEECH_API_KEY`/`SPEECH_BASE_URL` for Whisper and TTS (the OpenAI key is the fallback). For Ollama, start its service and run `ollama pull llama3.1`, then set `LLM_PROVIDER=ollama`. Set `LOCAL_ONLY=true` to force local inference with no remote fallback. Local voice uses faster-whisper and pyttsx3; local image understanding requires a local OpenAI-compatible vision endpoint.

Run the interactive client with `python -m src.cli`, push-to-talk voice with `python -m src.cli --voice`, or run the HTTP API with `uvicorn src.api:app --reload`. Chat is available at `POST /chat` with JSON `{"message":"Hello","session_id":"optional"}`; it also accepts up to four image data URLs and an optional audio data URL alongside text. Health is at `GET /health`. Session history is bounded in memory and is disabled by `DISABLE_CHAT_LOGGING=true`. The service has no authentication and should only be exposed to trusted clients.

Voice CLI records five seconds after each Enter press. During speech playback, Enter stops playback. A user-provided image or recording is sent to the configured vision/transcription service; only use providers appropriate for the sensitivity of the content. The screenshot tool captures the primary display only when the user explicitly asks a screen-related question.

Long-term memory is off by default. Set `JARVIS_MEMORY_ENABLED=true` to enable local SQLite memory. `JARVIS_MEMORY_DB` selects its path. Optional semantic recall requires both `JARVIS_MEMORY_ENABLED=true` and `JARVIS_MEMORY_VECTOR_ENABLED=true`; by default it uses local Ollama embeddings. Local-only mode rejects remote embedding endpoints. Memory commands are `/remember <text>`, `/forget <id>`, `/list_memories`, `/export_memories`, and `/delete_all_memories`. See `docs/PHASE3_SPEC.md` for privacy details.

Run tests with `pytest`.
