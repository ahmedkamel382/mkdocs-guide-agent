"""Unified multimodal Gemini embeddings (text + images in one 768-d space)."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from src.config import (
    EMBEDDING_DIMS,
    EMBEDDINGS_CACHE_PATH,
    get_runtime_models,
    load_gemini_api_key,
)


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _ensure_unit_norm(vec: list[float]) -> list[float]:
    """Verify unit L2 norm; explicitly normalize if deviation > 1e-4."""
    norm = _l2_norm(vec)
    if norm == 0.0:
        return vec
    if abs(norm - 1.0) > 1e-4:
        return [x / norm for x in vec]
    return vec


class GeminiMultimodalEmbedder:
    """Wrapper around native Google GenAI `gemini-embedding-2*` multimodal embeddings.

    Enforces all API constraints:
      - NEVER passes ``task_type``.
      - Embeds strictly ONE item per ``embed_content`` call.
      - Caches vectors by SHA-256 hash on disk to stay well within free-tier quotas.
      - Paces uncached calls (0.65s) with exponential backoff on 429/503.
      - Guarantees unit L2 norm (``||v||_2 ≈ 1.0000``) for cosine/dot equivalence.
    """

    def __init__(
        self,
        model: str | None = None,
        dims: int = EMBEDDING_DIMS,
        cache_path: Path | str = EMBEDDINGS_CACHE_PATH,
        pace_seconds: float = 0.65,
        max_retries: int = 5,
    ) -> None:
        models = get_runtime_models()
        self.model = model or models["embedding_model"]
        self.dims = dims
        self.cache_path = Path(cache_path)
        self.pace_seconds = pace_seconds
        self.max_retries = max_retries
        self._last_api_call = 0.0
        self._client: Any = None
        self._cache: dict[str, list[float]] = self._load_cache()
        self.cache_hits = 0
        self.api_calls = 0

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            api_key = load_gemini_api_key()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _load_cache(self) -> dict[str, list[float]]:
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        tmp.replace(self.cache_path)

    def _pace(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_api_call
        if self._last_api_call > 0 and elapsed < self.pace_seconds:
            time.sleep(self.pace_seconds - elapsed)
        self._last_api_call = time.monotonic()

    def _call_with_backoff(self, contents: Any) -> list[float]:
        from google.genai import types

        client = self._get_client()
        delay = 1.5
        last_err: Exception | None = None

        for attempt in range(self.max_retries):
            self._pace()
            try:
                # Strictly ONE item per call and NEVER pass task_type.
                resp = client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=types.EmbedContentConfig(output_dimensionality=self.dims),
                )
                self.api_calls += 1
                vec = [float(x) for x in resp.embeddings[0].values]
                return _ensure_unit_norm(vec)
            except Exception as exc:
                last_err = exc
                err_str = str(exc).upper()
                transient = any(
                    tok in err_str
                    for tok in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE", "RATE")
                )
                if not transient or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2.0

        assert last_err is not None
        raise last_err

    def _cache_key(self, modality: str, payload_bytes: bytes) -> str:
        digest = hashlib.sha256(payload_bytes).hexdigest()
        return f"{self.model}:{self.dims}:{modality}:{digest}"

    def embed_text(self, text: str, save: bool = True) -> list[float]:
        """Embed a single text string into a unit-normalized 768-d vector."""
        normalized_text = (text or "").strip()
        if not normalized_text:
            raise ValueError("Cannot embed empty or whitespace-only text.")
        key = self._cache_key("text", normalized_text.encode("utf-8"))
        if key in self._cache:
            self.cache_hits += 1
            return _ensure_unit_norm(self._cache[key])

        vec = self._call_with_backoff(contents=normalized_text)
        self._cache[key] = vec
        if save:
            self.save_cache()
        return vec

    def embed_image(self, image_path: Path | str, save: bool = True) -> list[float]:
        """Embed a single PNG image's raw bytes into the same 768-d multimodal space."""
        from google.genai import types

        path = Path(image_path)
        raw_bytes = path.read_bytes()
        key = self._cache_key("image", raw_bytes)
        if key in self._cache:
            self.cache_hits += 1
            return _ensure_unit_norm(self._cache[key])

        part = types.Part.from_bytes(data=raw_bytes, mime_type="image/png")
        vec = self._call_with_backoff(contents=part)
        self._cache[key] = vec
        if save:
            self.save_cache()
        return vec
