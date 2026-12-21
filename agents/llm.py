import os
import re
import threading
import time
from pathlib import Path
from openai import OpenAI, RateLimitError

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-2.5-flash"

_rate_lock = threading.Lock()
_last_call_at = 0.0


def _load_env_file():
    """Load key=value pairs from .env if present (without overriding existing env vars)."""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env_file()


def _wait_for_rate_limit():
    """Pace requests using LLM_RPM or LLM_MIN_DELAY_SECONDS to avoid exhausting free-tier quotas."""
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


def ask_llm(
    prompt: str,
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    max_tokens: int = 1024,
) -> str:
    """Call any OpenAI-compatible chat endpoint with rate limiting and 429 retry."""
    resolved_key = (api_key or os.environ.get("LLM_API_KEY", "")).strip()
    resolved_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)).strip()
    resolved_model = (model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)).strip()

    if not resolved_key:
        if "localhost" in resolved_url or "127.0.0.1" in resolved_url:
            resolved_key = "local"
        else:
            raise ValueError("LLM_API_KEY is required (set in .env, environment, or UI).")

    client = OpenAI(api_key=resolved_key, base_url=resolved_url)
    retry_delays = [5, 15, 30]

    for attempt in range(len(retry_delays) + 1):
        _wait_for_rate_limit()
        try:
            response = client.chat.completions.create(
                model=resolved_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            text = (response.choices[0].message.content or "").strip()
            return re.sub(r"```(?:json)?\s*", "", text).strip()
        except RateLimitError:
            if attempt >= len(retry_delays):
                raise
            time.sleep(retry_delays[attempt])
