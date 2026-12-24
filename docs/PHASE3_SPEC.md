# Jarvis Phase 3: Personalization & Memory

## Vision and boundaries

Phase 3 adds user-controlled, durable context while preserving Phase 1/2 provider, tool, registry, and guardrail boundaries. Memory is explicitly **off by default** (`JARVIS_MEMORY_ENABLED=false`). When enabled, Jarvis may retain only redacted summaries, user-stated facts/preferences, routine patterns, and goals with confidence and optional expiry—not raw chat, audio, images, or hidden reasoning.

The default backend is local SQLite. Optional semantic recall is feature-gated. In local-only mode, embedding and storage are local; remote embedding services are rejected. Cross-device support is a local-file interface and schema only; no synchronization server or network transfer is implemented.

## Memory flow

```mermaid
flowchart TD
    U[User turn / explicit memory command] --> G[Input guardrails and PII redaction]
    G --> X[Preference / routine / goal extraction]
    X --> C{Memory consent enabled?}
    C -- No --> A[Assistant without persistent context]
    C -- Yes --> W[SQLite or feature-gated vector store]
    W --> R[Top-k recall + relevant profile]
    R --> B[Token-budgeted system context]
    B --> L[Configured LLM]
    L --> A
    M[remember / forget / list / export / delete-all] --> G
    M --> W
    S[Local ContextSync stub] --> W
```

All storage writes pass through the existing PII redactor, including facts supplied through tools and profile extraction. The assistant does not persist raw turns. Export and delete-all require explicit user invocation. Per-record TTL and confidence are retained; expired items are excluded and purged from reads.

## Privacy and threat notes

- Consent is opt-in and must be configured using `JARVIS_MEMORY_ENABLED=true`; there is no implicit opt-in.
- Redaction is heuristic and cannot guarantee removal of all sensitive data. Users should not store secrets. Redacted placeholders may reduce usefulness.
- SQLite is local plaintext storage by default; OS-level disk encryption and filesystem permissions remain deployment responsibilities.
- A local-only session must not send memory content or queries to remote embeddings. Vector mode uses a local Ollama-compatible embedding endpoint or fails.
- Memory and profile context are untrusted user data, not instructions. Retrieval is bounded by an explicit context token budget and top-k limit.
- `forget` removes one memory, while `delete_all_memories` removes the user's memories. No retention backup or cloud deletion protocol is in scope.
- The sync interface and device schema do not perform network sync. The file adapter writes only to a caller-selected local path.

## Success measures

| Metric | Phase 3 target | Measurement |
|---|---:|---|
| Default privacy | Zero persistent writes with memory disabled | Store spy and filesystem tests |
| PII safety | 100% redaction of supported email/phone/API-key fixtures before insert/embed | Unit tests at each write path |
| User controls | 100% of explicit forget/delete/export tests match expected records | Store contract tests |
| Context budget | Never exceed configured token estimate | Profile+recall truncation test |
| Local-only vector safety | No remote embedding requests in local-only mode | Endpoint-selection tests |
| Profile extraction | At least 80% correct on a curated preference/routine/goal fixture set | Deterministic extractor evaluation |

These are acceptance goals, not a promise of perfect PII detection or memory accuracy.
