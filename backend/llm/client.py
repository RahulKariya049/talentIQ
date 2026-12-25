"""OpenAI-compatible LLM client wrapper (rate-limited, retry backoff) and FakeLLMClient."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from openai import APIStatusError, OpenAI, RateLimitError
from pydantic import BaseModel

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-2.5-flash"

_rate_lock = threading.Lock()
_last_call_at = 0.0
_env_loaded = False


def load_env_file() -> None:
    """Load key=value pairs from .env if present (without overriding existing env vars)."""
    global _env_loaded
    if _env_loaded:
        return
    env_path = Path(__file__).resolve().parents[2] / ".env"
    _env_loaded = True
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _wait_for_rate_limit() -> None:
    """Pace requests using LLM_RPM or LLM_MIN_DELAY_SECONDS to stay within free-tier quotas."""
    global _last_call_at
    rpm = float(os.environ.get("LLM_RPM", "10"))
    min_delay = float(os.environ.get("LLM_MIN_DELAY_SECONDS", str(60.0 / rpm if rpm > 0 else 0)))
    if min_delay <= 0:
        return

    with _rate_lock:
        elapsed = time.monotonic() - _last_call_at
        if _last_call_at > 0 and elapsed < min_delay:
            time.sleep(min_delay - elapsed)
        _last_call_at = time.monotonic()


class LLMResponse(BaseModel):
    """Normalized response returned by any LLMClient implementation."""

    raw_text: str
    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class LLMClient(Protocol):
    """Minimal protocol implemented by OpenAICompatClient and FakeLLMClient."""

    @property
    def model_id(self) -> str: ...

    def complete(
        self, system_prompt: str, user_prompt: str, *, max_tokens: int = 2048
    ) -> LLMResponse: ...


class OpenAICompatClient:
    """OpenAI-compatible client adapted from v1 with rate limiting, concurrency cap, and 429 retry."""

    def __init__(
        self,
        *,
        max_concurrency: int | None = None,
    ) -> None:
        load_env_file()
        self.base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).strip()
        self.model = os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip()
        resolved_key = os.environ.get("LLM_API_KEY", "").strip()
        if not resolved_key and ("localhost" in self.base_url or "127.0.0.1" in self.base_url):
            resolved_key = "local"
        self._api_key = resolved_key
        conc = (
            max_concurrency
            if max_concurrency is not None
            else int(os.environ.get("LLM_MAX_CONCURRENCY", "3"))
        )
        self._semaphore = threading.Semaphore(max(1, conc))
        self._client: OpenAI | None = None

    @property
    def model_id(self) -> str:
        return self.model

    def _get_client(self) -> OpenAI:
        if not self._api_key:
            raise ValueError("LLM_API_KEY is required for LLM_MODE=live.")
        if self._client is None:
            self._client = OpenAI(api_key=self._api_key, base_url=self.base_url)
        return self._client

    def complete(
        self, system_prompt: str, user_prompt: str, *, max_tokens: int = 2048
    ) -> LLMResponse:
        """Send a single temperature=0 chat completion request with 429/5xx backoff."""
        client = self._get_client()
        retry_delays = [5, 15, 30]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        with self._semaphore:
            for attempt in range(len(retry_delays) + 1):
                _wait_for_rate_limit()
                t0 = time.monotonic()
                try:
                    try:
                        resp = client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            temperature=0,
                            max_tokens=max_tokens,
                            response_format={"type": "json_object"},
                        )
                    except Exception as exc:
                        # Some OpenAI-compatible free-tier providers reject response_format.
                        if isinstance(exc, RateLimitError) or (
                            isinstance(exc, APIStatusError) and exc.status_code >= 500
                        ):
                            raise
                        resp = client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            temperature=0,
                            max_tokens=max_tokens,
                        )
                    latency_ms = (time.monotonic() - t0) * 1000.0
                    raw_text = (resp.choices[0].message.content or "").strip()
                    usage = getattr(resp, "usage", None)
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    return LLMResponse(
                        raw_text=raw_text,
                        model_id=self.model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        latency_ms=latency_ms,
                    )
                except RateLimitError:
                    if attempt >= len(retry_delays):
                        raise
                    time.sleep(retry_delays[attempt])
                except APIStatusError as exc:
                    if exc.status_code < 500 or attempt >= len(retry_delays):
                        raise
                    time.sleep(retry_delays[attempt])

        raise RuntimeError("LLM call exhausted retries unexpectedly.")


class FakeLLMClient:
    """Offline deterministic LLM client returning recorded responses for tests and CI."""

    def __init__(
        self,
        responses: Sequence[str] | Callable[[str, str], str],
        *,
        model_id: str = "fake-model-v1",
    ) -> None:
        self._model_id = model_id
        self._responses = responses
        self.call_count = 0
        self.calls: list[tuple[str, str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def complete(
        self, system_prompt: str, user_prompt: str, *, max_tokens: int = 2048
    ) -> LLMResponse:
        del max_tokens
        self.call_count += 1
        self.calls.append((system_prompt, user_prompt))
        if callable(self._responses):
            raw = self._responses(system_prompt, user_prompt)
        else:
            idx = min(self.call_count - 1, len(self._responses) - 1)
            raw = self._responses[idx]
        return LLMResponse(
            raw_text=raw,
            model_id=self._model_id,
            prompt_tokens=len(user_prompt) // 4,
            completion_tokens=len(raw) // 4,
            latency_ms=1.0,
        )
