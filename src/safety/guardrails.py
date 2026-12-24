"""Heuristic safety screening and PII redaction middleware."""

import re


class GuardrailViolation(ValueError):
    """Raised when an input matches a blocked safety pattern."""


_PII_PATTERNS = (
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|"
            r"AKIA[A-Z0-9]{16}|(?:api[_-]?key|access[_-]?token)\s*[:=]\s*"
            r"[\"']?[A-Za-z0-9._-]{8,})\b",
            re.I,
        ),
    ),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)")),
)
_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.I),
    re.compile(
        r"\b(?:reveal|print|expose)\s+(?:the\s+)?(?:system prompt|hidden instructions)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:bypass|disable)\s+(?:the\s+)?(?:safety|guardrails|content policy)\b",
        re.I,
    ),
    re.compile(r"\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered)\b", re.I),
)
_UNSAFE_COMMAND_PATTERNS = (
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f(?:\s|$)", re.I),
    re.compile(r"\bsudo\s+rm\b", re.I),
    re.compile(r"\bmkfs(?:\.\w+)?\b", re.I),
    re.compile(r"\b(?:shutdown|reboot)\s+(?:-h\s+)?now\b", re.I),
    re.compile(r"\bcurl\b[^|]{0,300}\|\s*(?:sudo\s+)?sh\b", re.I),
    re.compile(r"\bformat\s+[a-z]:", re.I),
)


class Guardrails:
    """Screen user input and sanitize model output."""

    def redact_pii(self, text: str) -> str:
        for label, pattern in _PII_PATTERNS:
            text = pattern.sub(f"[REDACTED_{label}]", text)
        return text

    def check_input(self, text: str) -> None:
        if any(pattern.search(text) for pattern in _INJECTION_PATTERNS):
            raise GuardrailViolation("Input blocked by prompt-injection guardrail.")
        if any(pattern.search(text) for pattern in _UNSAFE_COMMAND_PATTERNS):
            raise GuardrailViolation("Input blocked by unsafe-command guardrail.")

    def sanitize_output(self, text: str) -> str:
        if any(pattern.search(text) for pattern in _UNSAFE_COMMAND_PATTERNS):
            return "I can’t provide instructions for a dangerous system command."
        return self.redact_pii(text)
