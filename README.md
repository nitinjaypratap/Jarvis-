# Jarvis

Jarvis is a modular personal AI assistant. Phase 1 provides provider-neutral chat, registered tools, and privacy guardrails. Phase 2 adds image/screen understanding, Whisper speech input, and streaming speech synthesis.

## Requirements

- Python 3.11 or newer
- Either an OpenAI-compatible API key, or Ollama installed and running locally

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

For hosted text and vision inference, set `OPENAI_API_KEY` (or `VISION_API_KEY`) in `.env`. For local text inference, start Ollama and pull a model:

```bash
ollama pull llama3.1
```

Then set `LLM_PROVIDER=ollama`. Set `LOCAL_ONLY=true` to require local inference; remote vision is disabled in this mode and a local vision-compatible endpoint must be configured for image input.

Voice chat uses `SPEECH_API_KEY` (or `OPENAI_API_KEY`) with an OpenAI-compatible Whisper/TTS endpoint. To keep speech local, set `LOCAL_ONLY=true`; the local voice path uses faster-whisper and pyttsx3. Model weights may download on first local Whisper use.

## Run

```bash
# Interactive chat
python -m src.cli

# Push-to-talk voice chat (5-second recording per turn)
python -m src.cli --voice

# FastAPI server (http://127.0.0.1:8000)
uvicorn src.api:app --reload
```

`POST /chat` accepts `{"message": "Hello", "session_id": "optional-id"}` and responds with JSON containing `session_id` and `response`. `GET /health` checks service availability. Omit the session ID to create a new short-term session. History is kept in process memory only and bounded by `MAX_HISTORY_MESSAGES`; set `DISABLE_CHAT_LOGGING=true` to disable retention.

For multimodal turns, include `images` as up to four supported image data URLs, and/or `audio` as a WAV/MP3/MP4/WebM/OGG data URL. Transcribed audio is combined with `message` and image descriptions for the same assistant turn. Image bytes and audio are not retained in session history. To ask about the screen, explicitly request a screenshot or ask what is on screen; the `screenshot_reader` tool then captures the primary display. Press Enter during voice playback to interrupt it.

The API also accepts per-request `local_only` and `disable_chat_logging` booleans. Use these only on a trusted local service: Phase 1 does not provide authentication or multi-user isolation.

## Tools and guardrails

Available tools: `datetime_tool`, `calculator_tool` (AST-validated arithmetic only), `system_info_tool`, `image_analyzer`, and `screenshot_reader`. Screen capture and microphone recording are user-initiated. Inputs are screened for a few common prompt-injection and unsafe-command patterns. Email addresses, phone numbers, and common API-key formats are redacted before remote text inference and from model responses. These heuristics are defense in depth, not a complete security boundary.

## Tests and design

```bash
pytest
```

## Long-term memory and personalization

Memory is **off by default**. Enable it explicitly with `JARVIS_MEMORY_ENABLED=true` in `.env`; the default backend is local SQLite at `JARVIS_MEMORY_DB`. When enabled, Jarvis extracts only explicit first-person preferences, routines, and goals; other facts/summaries require the `remember` tool or command. Stored content is PII-redacted; raw conversation, image, and audio logs are not persisted. Records carry confidence and optional TTL. You can also use chat commands:

```text
/remember I prefer concise answers
/list_memories
/forget <memory-id>
/export_memories
/delete_all_memories
```

The assistant can also use memory tools (`remember`, `forget`, `list_memories`, `export_memories`, `delete_all_memories`, `recall_context`) plus grounded `plan_my_day` and `suggest_next_action` tools. Suggestions include memory IDs so their basis can be reviewed and corrected.

Semantic recall is separately opt-in with `JARVIS_MEMORY_VECTOR_ENABLED=true`. It uses local Ollama embeddings by default (`JARVIS_MEMORY_EMBEDDING_MODEL=nomic-embed-text`); set `JARVIS_MEMORY_EMBEDDING_PROVIDER=openai` and configure its URL/key only if remote embeddings are acceptable. `LOCAL_ONLY=true` always selects a local Ollama embedding endpoint and rejects non-local URLs. Recalled profile/context is limited by `MEMORY_TOP_K` and `MEMORY_CONTEXT_TOKEN_BUDGET`.

Memory SQLite is local plaintext; protect it with OS filesystem permissions/encryption. PII redaction is heuristic, so do not store secrets. Memory export, deletion, and local-file cross-device context support are user initiated; no remote sync server is included.

See [`docs/PHASE1_SPEC.md`](docs/PHASE1_SPEC.md), [`docs/PHASE2_SPEC.md`](docs/PHASE2_SPEC.md), and [`docs/PHASE3_SPEC.md`](docs/PHASE3_SPEC.md) for scope, architecture, and measurable targets.
