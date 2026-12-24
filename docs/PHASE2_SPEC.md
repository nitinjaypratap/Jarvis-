# Jarvis Phase 2: Multimodal Intelligence

## Vision

Phase 2 extends the provider-neutral Phase 1 assistant to interpret images and screen captures, accept spoken input, and produce spoken responses. Each modality is an optional adapter around the existing assistant, configuration, guardrails, and tool registry; text-only chat remains usable without audio devices.

## Scope and privacy

Included: OpenAI-compatible image understanding; explicit screen capture and screenshot Q&A; Whisper-compatible API and optional local faster-whisper transcription; pluggable TTS with streaming audio chunks; CLI voice turns; image and screenshot tools; mixed text/image conversation turns.

Out of scope: always-on microphone or background screen monitoring, speaker identification, video streams, persistent audio/image storage, wake-word detection, and guarantees of real-time full-duplex interruption. Capture and recording are user-initiated. Screen images and audio are sent only to the explicitly selected provider; local-only mode must never silently use a remote modality provider.

## Architecture

```mermaid
flowchart LR
    U[User] --> CLI[Text / voice CLI]
    U --> API[FastAPI]
    CLI --> STT[STT adapter: API or local Whisper]
    STT --> A[Assistant / multimodal session]
    API --> A
    A --> G[Phase 1 guardrails]
    A --> V[Vision adapter]
    A --> T[Tool registry]
    T --> IA[Image analyzer]
    T --> SR[Explicit screenshot reader]
    A --> L[Text LLM provider]
    L --> A
    A --> TTS[Streaming TTS adapter]
    TTS --> U
```

The assistant stores compact text conversation turns in process memory; image data is attached to the current user turn and is not placed into retained history. Audio is transcribed to text and discarded after processing. Image/screen capture, microphone recording, and TTS are opt-in actions. `LOCAL_ONLY=true` prevents remote vision/STT/TTS providers; local implementations must be selected and available or the action fails explicitly.

## Acceptance targets

| Metric | Target | Measurement |
|---|---:|---|
| Vision answer quality | At least 85% correct on a curated 30-image Q&A set | Human-scored answers, fixed model/version |
| STT quality | Word error rate under 15% on a 30-clip quiet speech set | Reference transcript comparison |
| TTS first audio | Under 1.5 s p95 after first response text on a stable network | 50 utterances, measure first audio chunk |
| Turn latency | Under 5 s p95 for a 5-second clip excluding model generation | Local capture, transcription and request timing |
| Privacy | No capture without invocation; no image bytes in retained chat history | Automated unit tests |
| Interruption | Stop current speech playback within 500 ms after explicit stop input | Manual CLI test on supported audio host |

These are evaluation goals, not performance or safety guarantees. Phase 2 image/audio adapters remain subject to provider terms and hardware availability.
