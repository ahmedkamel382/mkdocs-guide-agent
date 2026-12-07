"""Configuration, secret loading, and Gemini model discovery/locking."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ACCESS_TOKEN_PATH = PROJECT_ROOT / "access_token"
ENV_PATH = PROJECT_ROOT / ".env"

MKDOCS_DIR = PROJECT_ROOT / "mkdocs"
USER_GUIDE_DIR = MKDOCS_DIR / "docs" / "user-guide"
MKDOCS_IMG_DIR = MKDOCS_DIR / "docs" / "img"

CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "mkdocs_multimodal"
STATE_DB_DIR = PROJECT_ROOT / "state_db"
STATE_DB_PATH = STATE_DB_DIR / "checkpoints.sqlite"
ASSETS_DIR = PROJECT_ROOT / "assets"
INDEXED_IMG_DIR = ASSETS_DIR / "indexed_img"
AGENT_GRAPH_PATH = ASSETS_DIR / "agent_graph.png"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNTIME_MODELS_PATH = OUTPUTS_DIR / "runtime_models.json"
CACHE_DIR = PROJECT_ROOT / ".cache"
EMBEDDINGS_CACHE_PATH = CACHE_DIR / "embeddings_cache.json"

EMBEDDING_DIMS = 768

MAIN_CHAT_CANDIDATES: list[str] = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

HELPER_CHAT_CANDIDATES: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-2.5-flash-lite",
]

EMBEDDING_CANDIDATES: list[str] = [
    "gemini-embedding-2",
    "gemini-embedding-2-preview",
]

DEFAULT_MODELS: dict[str, Any] = {
    "main_chat_model": "gemini-3.5-flash-lite",
    "helper_chat_model": "gemini-3.5-flash-lite",
    "embedding_model": "gemini-embedding-2",
    "embedding_dims": EMBEDDING_DIMS,
}


def load_gemini_api_key() -> str:
    """Load Gemini API key in strict priority order and export to os.environ.

    Priority:
      1. Local gitignored ``access_token`` file.
      2. ``.env`` file or existing OS environment ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``.
    """
    key = ""
    if ACCESS_TOKEN_PATH.exists():
        raw = ACCESS_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if raw:
            key = raw.splitlines()[0].strip()

    if not key:
        if ENV_PATH.exists():
            load_dotenv(dotenv_path=ENV_PATH, override=False)
        key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )

    if not key or key == "your_google_ai_studio_free_tier_key":
        raise RuntimeError(
            "Gemini API key not found. Place your free-tier key in local "
            "`access_token` or set `GEMINI_API_KEY` in `.env`."
        )

    os.environ["GEMINI_API_KEY"] = key
    os.environ["GOOGLE_API_KEY"] = key
    return key


def get_runtime_models() -> dict[str, Any]:
    """Return locked runtime model configuration from disk or defaults."""
    if RUNTIME_MODELS_PATH.exists():
        try:
            data = json.loads(RUNTIME_MODELS_PATH.read_text(encoding="utf-8"))
            if (
                data.get("main_chat_model")
                and data.get("helper_chat_model")
                and data.get("embedding_model")
            ):
                return data
        except Exception:
            pass
    return dict(DEFAULT_MODELS)


def save_runtime_models(models: dict[str, Any]) -> None:
    """Persist locked working model names to outputs/runtime_models.json."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_MODELS_PATH.write_text(
        json.dumps(models, indent=2) + "\n", encoding="utf-8"
    )


def _make_tiny_png_bytes() -> bytes:
    """Generate a synthetic 32x32 PNG image in memory for multimodal smoke testing."""
    from PIL import Image

    img = Image.new("RGB", (32, 32), color=(45, 115, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def discover_and_lock_models() -> dict[str, Any]:
    """Probe Gemini chat & multimodal embedding models and lock the first working ones."""
    from google import genai
    from google.genai import types

    api_key = load_gemini_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=15000),
    )

    probe_log: dict[str, list[dict[str, str]]] = {
        "main_chat": [],
        "helper_chat": [],
        "embedding": [],
    }
    auth_errors: list[str] = []

    def _is_fatal_auth_error(err_str: str) -> bool:
        upper = err_str.upper()
        return any(
            tok in upper
            for tok in (
                "ACCESS_TOKEN_TYPE_UNSUPPORTED",
                "API_KEY_INVALID",
                "UNAUTHENTICATED",
                "PERMISSION_DENIED",
                "401",
            )
        )

    # 1. Main chat model
    main_model = None
    for candidate in MAIN_CHAT_CANDIDATES:
        try:
            resp = client.models.generate_content(
                model=candidate,
                contents="Reply with the single word OK.",
            )
            text = (resp.text or "").strip()
            probe_log["main_chat"].append(
                {"model": candidate, "status": "ok", "sample": text[:40]}
            )
            main_model = candidate
            break
        except Exception as exc:
            err = str(exc)
            probe_log["main_chat"].append(
                {"model": candidate, "status": "error", "error": err[:300]}
            )
            if _is_fatal_auth_error(err):
                auth_errors.append(f"{candidate}: {err}")

    if main_model is None:
        if auth_errors:
            raise RuntimeError(
                "FATAL AUTH FAILURE on all main chat candidates:\n"
                + "\n".join(auth_errors)
            )
        raise RuntimeError(
            f"No working main chat model found. Probe log: {probe_log['main_chat']}"
        )

    # 2. Fast helper chat model
    helper_candidates = list(HELPER_CHAT_CANDIDATES)
    if main_model not in helper_candidates:
        helper_candidates.append(main_model)

    helper_model = None
    for candidate in helper_candidates:
        try:
            resp = client.models.generate_content(
                model=candidate,
                contents="Reply with the single word OK.",
            )
            text = (resp.text or "").strip()
            probe_log["helper_chat"].append(
                {"model": candidate, "status": "ok", "sample": text[:40]}
            )
            helper_model = candidate
            break
        except Exception as exc:
            err = str(exc)
            probe_log["helper_chat"].append(
                {"model": candidate, "status": "error", "error": err[:300]}
            )
            if _is_fatal_auth_error(err):
                auth_errors.append(f"{candidate}: {err}")

    if helper_model is None:
        helper_model = main_model

    # 3. Multimodal embedding model (MUST pass both text and 32x32 PNG without task_type)
    tiny_png = _make_tiny_png_bytes()
    embedding_model = None
    for candidate in EMBEDDING_CANDIDATES:
        try:
            res_text = client.models.embed_content(
                model=candidate,
                contents="MkDocs navigation configuration test",
                config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMS),
            )
            vec_text = res_text.embeddings[0].values
            if len(vec_text) != EMBEDDING_DIMS:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMS} dims for text, got {len(vec_text)}"
                )

            res_img = client.models.embed_content(
                model=candidate,
                contents=types.Part.from_bytes(data=tiny_png, mime_type="image/png"),
                config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMS),
            )
            vec_img = res_img.embeddings[0].values
            if len(vec_img) != EMBEDDING_DIMS:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMS} dims for image, got {len(vec_img)}"
                )

            probe_log["embedding"].append(
                {
                    "model": candidate,
                    "status": "ok",
                    "text_dims": str(len(vec_text)),
                    "image_dims": str(len(vec_img)),
                }
            )
            embedding_model = candidate
            break
        except Exception as exc:
            err = str(exc)
            probe_log["embedding"].append(
                {"model": candidate, "status": "error", "error": err[:300]}
            )
            if _is_fatal_auth_error(err):
                auth_errors.append(f"{candidate}: {err}")

    if embedding_model is None:
        if auth_errors:
            raise RuntimeError(
                "FATAL AUTH FAILURE on all embedding candidates:\n"
                + "\n".join(auth_errors)
            )
        raise RuntimeError(
            f"No working multimodal embedding model found. Probe log: {probe_log['embedding']}"
        )

    locked = {
        "main_chat_model": main_model,
        "helper_chat_model": helper_model,
        "embedding_model": embedding_model,
        "embedding_dims": EMBEDDING_DIMS,
        "probe_log": probe_log,
    }
    save_runtime_models(locked)
    return locked


if __name__ == "__main__":
    result = discover_and_lock_models()
    print("[AUTH OK]")
    print(
        json.dumps(
            {
                "main_chat_model": result["main_chat_model"],
                "helper_chat_model": result["helper_chat_model"],
                "embedding_model": result["embedding_model"],
                "embedding_dims": result["embedding_dims"],
            },
            indent=2,
        )
    )
