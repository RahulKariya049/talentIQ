"""On-disk deterministic cache for L2 Extractor LLM responses."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "cache" / "llm"
SCHEMA_VERSION = "1.0"


class CacheEntry(BaseModel):
    """Persisted record of a successful LLM extraction call."""

    key: str
    raw_response: str
    parsed_json: dict[str, Any]
    model_id: str
    prompt_version: str
    schema_version: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    timestamp: str = ""


def make_cache_key(
    provider_model_id: str,
    prompt_version: str,
    schema_version: str,
    llm_text: str,
) -> str:
    """Compute SHA-256 cache key from model id, prompt/schema versions, and redacted text."""
    payload = f"{provider_model_id}\n{prompt_version}\n{schema_version}\n{llm_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMCache:
    """File-backed JSON cache storing one file per cache key under cache/llm/."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> CacheEntry | None:
        """Return cached entry for key, or None on miss or corrupted cache file."""
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return CacheEntry.model_validate(data)
        except (OSError, ValueError, TypeError, ValidationError):
            return None

    def put(
        self,
        *,
        key: str,
        raw_response: str,
        parsed_json: dict[str, Any],
        model_id: str,
        prompt_version: str,
        schema_version: str = SCHEMA_VERSION,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> Path:
        """Write a successful extraction entry to disk atomically."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        entry = CacheEntry(
            key=key,
            raw_response=raw_response,
            parsed_json=parsed_json,
            model_id=model_id,
            prompt_version=prompt_version,
            schema_version=schema_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            timestamp=datetime.now(UTC).isoformat(),
        )
        path = self._entry_path(key)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(entry.model_dump(), indent=2), encoding="utf-8")
        tmp_path.replace(path)
        return path
