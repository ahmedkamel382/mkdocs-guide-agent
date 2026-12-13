"""Agent tools: multimodal MkDocs documentation search and timezone-aware clock."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool

from src.embeddings import GeminiMultimodalEmbedder
from src.vectordb import MkDocsVectorDB

# Empirically calibrated cross-modal cosine threshold for gemini-embedding-2 (768-d):
# Filters unrelated text->image noise (<= 0.41) while retaining genuine visual
# screenshot matches (>= 0.42).
IMAGE_MIN_SIM: float = 0.42


@lru_cache(maxsize=1)
def get_embedder() -> GeminiMultimodalEmbedder:
    return GeminiMultimodalEmbedder()


@lru_cache(maxsize=1)
def get_vectordb() -> MkDocsVectorDB:
    return MkDocsVectorDB()


def reset_tool_singletons() -> None:
    """Clear cached embedder/vectordb singletons (e.g., after re-ingestion)."""
    get_embedder.cache_clear()
    get_vectordb.cache_clear()


def retrieve_mkdocs_context(
    query: str,
    k_text: int = 4,
    k_images: int = 2,
    min_image_sim: float = IMAGE_MIN_SIM,
) -> dict[str, Any]:
    """Retrieve structured top-k text chunks and cross-modal image hits from ChromaDB."""
    clean_query = (query or "").strip()
    if not clean_query:
        return {
            "query": "",
            "text_hits": [],
            "image_hits": [],
        }
    embedder = get_embedder()
    db = get_vectordb()
    query_vec = embedder.embed_text(clean_query)
    text_hits = db.query_text(query_vec, k=k_text)
    image_hits = db.query_images(query_vec, k=k_images, min_sim=min_image_sim)
    return {
        "query": clean_query,
        "text_hits": text_hits,
        "image_hits": image_hits,
    }


def format_retrieval_for_llm(retrieval: dict[str, Any]) -> str:
    """Format retrieved raw Markdown chunks and matched images for the agent."""
    lines: list[str] = []
    text_hits = retrieval.get("text_hits", [])
    image_hits = retrieval.get("image_hits", [])

    if text_hits:
        lines.append("[Retrieved MkDocs Documentation Chunks]")
        for i, hit in enumerate(text_hits, start=1):
            lines.append(
                f"\n--- Chunk {i} | source: {hit['source']} | "
                f"section: {hit['breadcrumb']} | cosine: {hit['similarity']:.4f} ---"
            )
            lines.append(hit["raw_markdown"])
    else:
        lines.append("[Retrieved MkDocs Documentation Chunks]\nNo matching text chunks found.")

    if image_hits:
        lines.append("\n[Relevant Documentation Images]")
        lines.append(
            "(Use ONLY these verified `assets/indexed_img/...` paths when citing "
            "or displaying screenshots; NEVER emit relative `../img/` or `../../img/` paths.)"
        )
        for i, img in enumerate(image_hits, start=1):
            lines.append(
                f"- Image {i}: source={img['source']} | image_path={img['image_path']} | "
                f"alt_text=\"{img['alt_text']}\" | referenced_in={img['referenced_in']} | "
                f"cosine={img['similarity']:.4f}"
            )

    return "\n".join(lines)


@tool
def search_mkdocs_docs(query: str) -> str:
    """Search official MkDocs user-guide documentation and screenshots.

    Use this tool for ANY question about MkDocs configuration (`mkdocs.yml`),
    `nav`, `copyright`, themes, customization, CLI commands, installation,
    deployment, writing Markdown pages, or visual layout screenshots.
    Include "MkDocs" in your query when searching for layout or theme screenshots.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return (
            "Error: Search query cannot be empty. Please provide a non-empty "
            "MkDocs documentation query."
        )
    retrieval = retrieve_mkdocs_context(
        query=clean_query, k_text=4, k_images=2, min_image_sim=IMAGE_MIN_SIM
    )
    return format_retrieval_for_llm(retrieval)


@tool
def get_time(timezone: str = "UTC") -> str:
    """Get the current weekday, full date, year, and time in an IANA timezone.

    Args:
        timezone: IANA timezone name such as 'UTC', 'Africa/Cairo',
            'America/New_York', or 'Europe/London'. Defaults to 'UTC'.
    """
    tz_clean = (timezone or "UTC").strip()
    if not tz_clean or tz_clean.lower() == "local":
        tz_clean = "UTC"

    try:
        tz_obj = ZoneInfo(tz_clean)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return (
            f"Error: Unknown timezone '{timezone}'. Please use a valid IANA "
            "timezone identifier such as 'UTC', 'Africa/Cairo', "
            "'America/New_York', or 'Europe/London'."
        )

    now = datetime.now(tz_obj)
    return (
        f"Timezone: {tz_clean} | "
        f"Weekday: {now.strftime('%A')} | "
        f"Date: {now.strftime('%Y-%m-%d')} ({now.strftime('%B %d, %Y')}) | "
        f"Year: {now.year} | "
        f"Time: {now.strftime('%H:%M:%S %Z')}"
    )


TOOLS = [search_mkdocs_docs, get_time]
