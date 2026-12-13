"""Bonus 2B — Streamlit Interactive UI for the MkDocs Guide Agent."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from src.agent import build_agent, run_agent_turn
from src.config import PROJECT_ROOT, STATE_DB_PATH, get_runtime_models
from src.tools import get_vectordb

st.set_page_config(
    page_title="MkDocs Guide Agent",
    page_icon="📘",
    layout="wide",
)


@st.cache_resource
def _load_agent_runtime() -> tuple[Any, Any, Any]:
    return build_agent(db_path=STATE_DB_PATH)


@st.cache_resource
def _load_vectordb_stats() -> dict[str, Any]:
    db = get_vectordb()
    counts = db.count_by_modality()
    return {
        "collection": db.collection_name,
        "space": db.distance_space(),
        "text_chunks": counts["text"],
        "indexed_images": counts["image"],
    }


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = "streamlit-thread-1"
    if "user_id" not in st.session_state:
        st.session_state.user_id = "student"
    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {}
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _render_trace_and_images(entry: dict[str, Any]) -> None:
    tool_calls = entry.get("tool_calls", [])
    images = entry.get("retrieved_images", [])

    with st.expander("Agent Trace & Retrieved Context", expanded=False):
        if tool_calls:
            for idx, tc in enumerate(tool_calls, start=1):
                st.markdown(
                    f"**Tool {idx}:** `{tc['name']}` with args `{json.dumps(tc.get('args', {}))}`"
                )
                output = tc.get("output", "")
                if output:
                    st.code(output[:2500], language="markdown")
        else:
            st.info("No tools called on this turn (direct response).")

    if images:
        valid_images: list[tuple[dict[str, Any], Path]] = []
        for img in images:
            img_rel = str(img.get("image_path") or "").strip()
            if not img_rel:
                continue
            img_abs = Path(img_rel)
            if not img_abs.is_absolute():
                img_abs = PROJECT_ROOT / img_abs
            if img_abs.exists() and img_abs.is_file():
                valid_images.append((img, img_abs))

        if valid_images:
            st.markdown("**Retrieved Documentation Screenshots:**")
            cols = st.columns(min(len(valid_images), 2))
            for idx, (img, img_abs) in enumerate(valid_images):
                with cols[idx % len(cols)]:
                    caption = (
                        f"{img.get('source', img_abs.name)} — {img.get('alt_text', '')} "
                        f"(cosine={float(img.get('similarity', 0.0)):.4f})"
                    )
                    st.image(str(img_abs), caption=caption, width="stretch")


def main() -> None:
    _init_session()
    models = get_runtime_models()
    db_stats = _load_vectordb_stats()
    graph, store, _ = _load_agent_runtime()

    st.title("MkDocs Guide Agent")
    st.caption(
        "Agentic Multimodal RAG powered by LangGraph + Persistent ChromaDB (cosine) + Gemini API"
    )

    with st.sidebar:
        st.header("Session Controls")
        st.session_state.user_id = st.text_input(
            "User ID (Long-Term Memory)", value=st.session_state.user_id
        )
        st.session_state.thread_id = st.text_input(
            "Thread ID (SQLite Checkpoint)", value=st.session_state.thread_id
        )
        if st.button("New Thread", width="stretch"):
            st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:6]}"
            st.rerun()

        st.divider()
        st.header("Vector DB & Models")
        c1, c2 = st.columns(2)
        c1.metric("Text Chunks", db_stats["text_chunks"])
        c2.metric("Images", db_stats["indexed_images"])
        st.markdown(f"- **Space:** `hnsw:space=\"{db_stats['space']}\"`")
        st.markdown(f"- **Main LLM:** `{models['main_chat_model']}`")
        st.markdown(f"- **Helper LLM:** `{models['helper_chat_model']}`")
        st.markdown(
            f"- **Embeddings:** `{models['embedding_model']}` ({models.get('embedding_dims', 768)}-d)"
        )

        st.divider()
        st.header("Long-Term Memory")
        uid = st.session_state.user_id.strip() or "default"
        mem_items = [
            str(item.value.get("fact", ""))
            for item in store.search(("memories", uid))
            if item.value.get("fact")
        ]
        if mem_items:
            for fact in mem_items:
                st.markdown(f"- {fact}")
        else:
            st.caption("No stored memories for this user yet.")

        st.divider()
        st.header("Quick-Test Prompts")
        quick_prompts = [
            ("Q1: Docs Only (Nav)", "How do I add a page to the navigation?"),
            ("Q3: Time Only", "What's today's date?"),
            (
                "Q4: Both Tools (Copyright)",
                "Give me the `copyright` line for my mkdocs.yml with the current year.",
            ),
            ("Q5: No Tool (Greeting)", "Hi, what can you help me with?"),
            (
                "Q6: Multimodal Screenshot",
                "What does the default MkDocs initial site layout look like? Show me any relevant screenshot from the docs.",
            ),
        ]
        for label, prompt_text in quick_prompts:
            if st.button(label, width="stretch"):
                st.session_state.pending_prompt = prompt_text

    tid = st.session_state.thread_id.strip() or "default"
    history: list[dict[str, Any]] = st.session_state.chat_histories.setdefault(tid, [])

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_trace_and_images(msg)

    user_input = st.chat_input("Ask about MkDocs configuration, themes, screenshots, or time...")
    active_prompt = (user_input or st.session_state.pending_prompt or "").strip()
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if active_prompt:
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking & retrieving from MkDocs knowledge base..."):
                    trace = run_agent_turn(
                        graph=graph,
                        store=store,
                        message=active_prompt,
                        thread_id=tid,
                        user_id=uid,
                    )
            except Exception as exc:
                st.error(
                    f"Unable to complete your request: {exc}\n\n"
                    "Try clicking **New Thread** in the sidebar or re-sending your question."
                )
                return

            assistant_entry = {
                "role": "assistant",
                "content": trace["answer"],
                "tool_calls": trace["tool_calls"],
                "retrieved_images": trace["retrieved_images"],
            }
            history.append({"role": "user", "content": active_prompt})
            history.append(assistant_entry)
            st.rerun()


if __name__ == "__main__":
    main()
