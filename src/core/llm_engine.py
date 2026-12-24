from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError


class LLMProviderError(RuntimeError):
    """Raised when a provider cannot complete a request."""


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Completion(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


class BaseLLMProvider(ABC):
    """Provider-neutral interface used by the assistant."""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        """Return a completion, optionally including registered tool calls."""

    @abstractmethod
    async def stream(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        """Stream response text chunks without tool calling."""

    async def close(self) -> None:
        """Release provider resources, if any."""


class OpenAICompatibleProvider(BaseLLMProvider):
    """Client for OpenAI Chat Completions-compatible endpoints, including Ollama."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 60,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        response = await self._post_with_retries(payload)
        try:
            choice = response["choices"][0]["message"]
            calls = []
            for item in choice.get("tool_calls", []):
                arguments = json.loads(item["function"].get("arguments") or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                calls.append(
                    ToolCall(
                        id=item["id"],
                        name=item["function"]["name"],
                        arguments=arguments,
                    )
                )
            return Completion(content=choice.get("content") or "", tool_calls=calls)
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            ValidationError,
        ) as exc:
            raise LLMProviderError("Provider returned an invalid completion.") from exc

    async def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post("chat/completions", json=payload)
                response.raise_for_status()
                try:
                    body = response.json()
                except ValueError as exc:
                    raise LLMProviderError("Provider returned invalid JSON.") from exc
                if not isinstance(body, dict):
                    raise LLMProviderError("Provider returned an invalid response.")
                return body
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code == 429 or exc.response.status_code >= 500
                if not retryable or attempt == self.max_retries:
                    raise LLMProviderError(
                        f"Provider request failed with HTTP {exc.response.status_code}."
                    ) from exc
            except httpx.RequestError as exc:
                if attempt == self.max_retries:
                    raise LLMProviderError("Provider request failed.") from exc
            await asyncio.sleep(min(0.25 * (2**attempt), 2))
        raise LLMProviderError("Provider request failed.")

    async def stream(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        payload = {"model": self.model, "messages": messages, "stream": True}
        for attempt in range(self.max_retries + 1):
            emitted = False
            try:
                async with self._client.stream(
                    "POST", "chat/completions", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        chunk = json.loads(data)
                        text = chunk["choices"][0].get("delta", {}).get("content")
                        if text:
                            emitted = True
                            yield text
                return
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code == 429 or exc.response.status_code >= 500
                if not retryable or emitted or attempt == self.max_retries:
                    raise LLMProviderError(
                        f"Provider stream failed with HTTP {exc.response.status_code}."
                    ) from exc
            except (
                httpx.RequestError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                if emitted or attempt == self.max_retries:
                    raise LLMProviderError("Provider stream failed.") from exc
            await asyncio.sleep(min(0.25 * (2**attempt), 2))

    async def close(self) -> None:
        await self._client.aclose()


def build_provider(
    provider: str,
    *,
    openai_base_url: str,
    openai_model: str,
    openai_api_key: str,
    ollama_base_url: str,
    ollama_model: str,
    timeout_seconds: float,
    max_retries: int,
) -> BaseLLMProvider:
    if provider == "ollama":
        base_url, model, api_key = ollama_base_url, ollama_model, ""
    elif provider == "openai":
        base_url, model, api_key = openai_base_url, openai_model, openai_api_key
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    return OpenAICompatibleProvider(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )
