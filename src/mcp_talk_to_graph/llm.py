"""Minimal LLM client over plain HTTP (no provider SDKs).

LLM_PROVIDER: `ollama` / `openai` (OpenAI-compatible chat completions) or `anthropic`.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_OLLAMA_URL = "http://localhost:11434/v1"
_OPENAI_URL = "https://api.openai.com/v1"
_ANTHROPIC_URL = "https://api.anthropic.com/v1"
_TIMEOUT_SECONDS = 120


class LlmError(Exception):
    """The LLM is misconfigured or the call failed."""


class LlmClient:
    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
        self.model = model or os.getenv("LLM_MODEL", "llama3.2")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        base_url = base_url or os.getenv("LLM_BASE_URL", "")
        defaults = {"ollama": _OLLAMA_URL, "openai": _OPENAI_URL, "anthropic": _ANTHROPIC_URL}
        if self.provider not in defaults:
            raise LlmError(f"Unsupported LLM_PROVIDER {self.provider!r}; use ollama, openai or anthropic.")
        if self.provider != "ollama" and not self.api_key:
            raise LlmError("LLM_API_KEY is required for this provider.")
        self.base_url = (base_url or defaults[self.provider]).rstrip("/")
        logger.info("LLM client ready (provider=%s, model=%s, base_url=%s)", self.provider, self.model, self.base_url)

    def call(self, system_prompt: str, user_message: str) -> str:
        logger.info("LLM request (provider=%s, model=%s, prompt_chars=%d)", self.provider, self.model, len(system_prompt) + len(user_message))
        started = time.perf_counter()
        try:
            text = self._call(system_prompt, user_message)
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            logger.error("LLM call failed after %.2fs: %s", time.perf_counter() - started, exc)
            raise LlmError(f"LLM call failed: {exc}") from exc
        logger.info("LLM response received in %.2fs (chars=%d)", time.perf_counter() - started, len(text))
        return text

    def _call(self, system_prompt: str, user_message: str) -> str:
        try:
            if self.provider == "anthropic":
                response = httpx.post(
                    f"{self.base_url}/messages",
                    headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                    json={
                        "model": self.model,
                        "max_tokens": 4096,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_message}],
                    },
                    timeout=_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                return response.json()["content"][0]["text"]
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                },
                timeout=_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LlmError(f"LLM call failed: {exc}") from exc
