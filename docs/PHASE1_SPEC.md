# Jarvis Phase 1: Foundation

## Vision

Jarvis is a personal, proactive, multimodal assistant built from replaceable components. Phase 1 establishes the secure, testable conversational core on which future vision, voice, memory, and agent capabilities can be added without tying the application to a single model vendor.

## Phase 1 scope

**Included**

- Python application with provider abstraction for OpenAI-compatible APIs and Ollama.
- CLI and FastAPI chat interfaces with bounded, process-local session history.
- A bounded tool-calling loop and registry with date/time, arithmetic, and basic system status tools.
- Input/output screening, PII redaction, and local-only / no-history privacy controls.
- Configuration through environment variables, focused tests, and setup documentation.

**Explicitly out of scope**

- Image/video understanding, speech recognition/synthesis, persistent or vector memory, autonomous/background agents, authentication, multi-user isolation, and production deployment.
- Guaranteed detection of every PII value, prompt injection, or harmful model output. The Phase 1 rules are defense-in-depth heuristics, not a security boundary.
- Arbitrary shell execution, filesystem tools, or unrestricted code evaluation.

## High-level architecture

```mermaid
flowchart TD
    U[User] --> I[CLI / FastAPI]
    I --> A[Assistant orchestration]
    A --> G[Input guardrails and PII redaction]
    G --> P[BaseLLMProvider]
    P --> O[OpenAI-compatible API]
    P --> L[Ollama local API]
    A <--> H[Bounded in-memory session history]
    A --> R[Tool registry]
    R --> D[Date/time tool]
    R --> C[Safe calculator]
    R --> S[System information tool]
    A --> OG[Output guardrails]
    OG --> U
```

The assistant chooses a configured provider, applies input screening before sending messages, and handles only registered tool calls. `LOCAL_ONLY=true` selects Ollama and fails if Ollama is unavailable; it never falls back to a hosted provider. History is process-local and bounded; `DISABLE_CHAT_LOGGING=true` disables history retention. No database or file-based conversation logging is part of this phase.

## Success metrics

These are initial measurable acceptance targets for a local development environment; record the model, hardware, and network conditions when benchmarking.

| Metric | Phase 1 target | Measurement |
|---|---:|---|
| Local API overhead | p95 under 150 ms excluding model inference | 100 `/health` and mocked `/chat` requests on a development host |
| Tool-call accuracy | At least 90% on a 30-prompt date, arithmetic, and system-info evaluation set | Correct registered tool and correct result, manually scored |
| Guardrail catch rate | At least 95% on a 40-case curated set of supported injection and dangerous-command patterns | Blocked supported patterns divided by test patterns |
| PII redaction | 100% for the supported email, phone, and API-key fixtures | Automated unit tests over the fixture set |
| History/privacy behavior | No prior-turn context and no retained turn when logging is disabled | Automated assistant/API tests |
| Provider resilience | Retry transient failures up to configured attempts; never retry permanent 4xx responses | Mocked HTTP tests |

These are testable targets, not claims that heuristic guardrails can provide complete protection.
