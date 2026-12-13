"""Automated pytest verification suite for the MkDocs Guide Agent (Step 10)."""

from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import (
    _is_non_fact_response,
    _sanitize_messages_for_gemini,
    build_agent,
    run_agent_turn,
)
from src.chunking import chunk_markdown_document, has_unclosed_code_fence
from src.cleaning import clean_markdown_for_embedding
from src.config import PROJECT_ROOT
from src.tools import get_time, retrieve_mkdocs_context, search_mkdocs_docs
from src.vectordb import MkDocsVectorDB


def test_cleaning_preserves_yaml_and_strips_noise() -> None:
    raw = (
        "---\ntitle: Sample\n---\n"
        "<!-- secret comment -->\n"
        '<div class="box"><p>Hello <span>World</span></p></div>\n\n'
        '!!! note "Nav Tip"\n'
        "    Configure [navigation docs](https://www.mkdocs.org/user-guide/writing-your-docs/).\n\n"
        "![Layout](../img/initial-layout.png)\n\n"
        "```yaml\n"
        "# YAML comment stays untouched\n"
        "nav:\n"
        "  - Home: index.md\n"
        "  - About: about.md\n"
        "```\n"
    )
    cleaned = clean_markdown_for_embedding(raw)

    assert "title: Sample" not in cleaned
    assert "secret comment" not in cleaned
    assert "<div" not in cleaned and "<span>" not in cleaned
    assert "Hello World" in cleaned
    assert "Note (Nav Tip):" in cleaned
    assert "navigation docs" in cleaned
    assert "https://www.mkdocs.org" not in cleaned
    assert "[Image: Layout]" in cleaned
    # YAML fenced code block and exact indentation must remain untouched
    assert "```yaml\n# YAML comment stays untouched\nnav:\n  - Home: index.md\n  - About: about.md\n```" in cleaned


def test_cleaning_strips_autolinks_without_double_spaces() -> None:
    raw = (
        "    available on all keyboards. You may use <https://keycode.info/> to determine\n"
        "    the key code, or contact <mailto:docs@example.com> for help.\n\n"
        "```yaml\n"
        "site_url: https://example.com/  # keep  two  spaces inside code\n"
        "```\n"
    )
    cleaned = clean_markdown_for_embedding(raw)

    assert "<https://keycode.info/>" not in cleaned
    assert "<mailto:docs@example.com>" not in cleaned
    assert "You may use to determine" in cleaned
    assert "You may use  to determine" not in cleaned
    assert "contact for help." in cleaned
    for prose_line in cleaned.split("```yaml")[0].splitlines():
        assert "  " not in prose_line.lstrip()
    assert "site_url: https://example.com/  # keep  two  spaces inside code" in cleaned


def test_chunker_breadcrumbs_and_atomic_code_fences() -> None:
    long_prose = ("MkDocs builds fast static documentation sites from Markdown files. " * 25).strip()
    raw = (
        "# Configuration\n\n"
        "## Documentation layout\n\n"
        "### nav\n\n"
        f"{long_prose}\n\n"
        "```yaml\n"
        "# This hash comment is NOT a markdown heading\n"
        "nav:\n"
        "  - Home: index.md\n"
        "  - User Guide:\n"
        "      - Writing your docs: writing-your-docs.md\n"
        "      - Styling your docs: styling-your-docs.md\n"
        "```\n\n"
        f"{long_prose}\n"
    )
    chunks = chunk_markdown_document(raw, source="user-guide/configuration.md", max_chars=1200, overlap_chars=150)

    assert len(chunks) >= 2
    for c in chunks:
        assert c.cleaned_text.startswith("[Configuration > Documentation layout > nav]\n")
        assert c.raw_markdown.startswith("[Configuration > Documentation layout > nav]\n")
        assert not has_unclosed_code_fence(c.raw_markdown)
        assert not has_unclosed_code_fence(c.cleaned_text)

    # Confirm the YAML fence stayed intact inside a single chunk
    yaml_chunks = [c for c in chunks if "# This hash comment is NOT a markdown heading" in c.raw_markdown]
    assert len(yaml_chunks) == 1
    assert "Styling your docs: styling-your-docs.md" in yaml_chunks[0].raw_markdown


def test_vectordb_cosine_norms_and_multimodal_query() -> None:
    db = MkDocsVectorDB()
    assert db.distance_space() == "cosine"

    counts = db.count_by_modality()
    assert counts["text"] > 50
    assert counts["image"] >= 5

    # Verify unit L2 norms across all stored vectors
    all_vecs = db.collection.get(include=["embeddings"])["embeddings"]
    norms = np.linalg.norm(np.array(all_vecs, dtype=np.float64), axis=1)
    assert 0.999 <= float(np.mean(norms)) <= 1.001
    assert 0.998 <= float(np.min(norms)) <= 1.002

    # Verify both text and image queries return hits
    sample_vec = all_vecs[0]
    text_hits = db.query_text(list(sample_vec), k=3)
    img_hits = db.query_images(list(sample_vec), k=2, min_sim=-1.0)
    assert len(text_hits) == 3
    assert len(img_hits) == 2


def test_tools_get_time_and_search_docs() -> None:
    utc_out = get_time.invoke({"timezone": "UTC"})
    assert "Timezone: UTC" in utc_out
    assert "Year:" in utc_out

    empty_tz = get_time.invoke({"timezone": ""})
    assert "Timezone: UTC" in empty_tz

    local_tz = get_time.invoke({"timezone": "local"})
    assert "Timezone: UTC" in local_tz

    bad_tz = get_time.invoke({"timezone": "Invalid/Mars_City"})
    assert "Error" in bad_tz or "Unknown timezone" in bad_tz

    path_tz = get_time.invoke({"timezone": "/UTC"})
    assert "Error" in path_tz or "Unknown timezone" in path_tz

    empty_docs = search_mkdocs_docs.invoke({"query": "   "})
    assert "Error" in empty_docs

    empty_ret = retrieve_mkdocs_context("   ")
    assert empty_ret["text_hits"] == [] and empty_ret["image_hits"] == []

    docs_out = search_mkdocs_docs.invoke({"query": "navigation"})
    assert "[Retrieved MkDocs Documentation Chunks]" in docs_out
    assert "nav" in docs_out.lower()


def test_sanitize_messages_for_gemini_and_non_fact_filter() -> None:
    # 1. Leading AIMessage(tool_calls) + ToolMessage + AIMessage dropped before HumanMessage
    case_leading = [
        AIMessage(content="", tool_calls=[{"name": "get_time", "args": {"timezone": "UTC"}, "id": "tc1"}]),
        ToolMessage(content="Timezone: UTC", tool_call_id="tc1", name="get_time"),
        AIMessage(content="ok"),
        HumanMessage(content="What time is it?"),
    ]
    san_leading = _sanitize_messages_for_gemini(case_leading)
    assert len(san_leading) == 1
    assert isinstance(san_leading[0], HumanMessage)
    assert san_leading[0].content == "What time is it?"

    # 2. Dangling AIMessage(tool_calls) followed directly by HumanMessage (crashed tool turn)
    case_dangling = [
        HumanMessage(content="First"),
        AIMessage(content="", tool_calls=[{"name": "get_time", "args": {"timezone": "UTC"}, "id": "tc2"}]),
        HumanMessage(content="Retry"),
    ]
    san_dangling = _sanitize_messages_for_gemini(case_dangling)
    assert len(san_dangling) == 1
    assert isinstance(san_dangling[0], HumanMessage)
    assert "First" in san_dangling[0].content and "Retry" in san_dangling[0].content

    # 3. Orphaned ToolMessage dropped
    case_orphan = [
        HumanMessage(content="Hello"),
        ToolMessage(content="orphan", tool_call_id="bad-id", name="get_time"),
        AIMessage(content="Hi there!"),
    ]
    san_orphan = _sanitize_messages_for_gemini(case_orphan)
    assert [m.__class__.__name__ for m in san_orphan] == ["HumanMessage", "AIMessage"]

    # 4. AIMessage(tool_calls) immediately after plain AIMessage + empty AIMessage dropped
    case_invalid_tc = [
        HumanMessage(content="Hi"),
        AIMessage(content="Hello!"),
        AIMessage(content="", tool_calls=[{"name": "get_time", "args": {"timezone": "UTC"}, "id": "tc3"}]),
        ToolMessage(content="Timezone: UTC", tool_call_id="tc3", name="get_time"),
        AIMessage(content=""),
        HumanMessage(content="Next"),
    ]
    san_invalid_tc = _sanitize_messages_for_gemini(case_invalid_tc)
    assert [m.__class__.__name__ for m in san_invalid_tc] == ["HumanMessage", "AIMessage", "HumanMessage"]

    # 5. Valid tool-call cycle preserved intact
    case_valid = [
        HumanMessage(content="What time is it?"),
        AIMessage(content="", tool_calls=[{"name": "get_time", "args": {"timezone": "UTC"}, "id": "tc4"}]),
        ToolMessage(content="Timezone: UTC | Year: 2026", tool_call_id="tc4", name="get_time"),
        AIMessage(content="It is UTC."),
        HumanMessage(content="Thanks"),
    ]
    san_valid = _sanitize_messages_for_gemini(case_valid)
    assert len(san_valid) == 5
    assert isinstance(san_valid[0], HumanMessage)
    assert isinstance(san_valid[1], AIMessage) and san_valid[1].tool_calls
    assert isinstance(san_valid[2], ToolMessage)

    # 6. remember_node non-fact filtering
    for non_fact in (
        "",
        "NONE",
        "None.",
        "No personal facts found.",
        "No lasting personal facts in this message.",
        "The message does not contain any personal facts.",
    ):
        assert _is_non_fact_response(non_fact)
    assert not _is_non_fact_response("User lives in Cairo and is building an MkDocs site.")


def test_multi_turn_summarization_with_tool_calls(tmp_path: Path) -> None:
    db_path = tmp_path / "summary_test.sqlite"
    graph, store, conn = build_agent(db_path=db_path)
    try:
        tid = "pytest-summary-thread"
        uid = "pytest-summary-user"
        prompts = [
            "Hi, what can you help me with?",
            "How do I add a page to the navigation?",
            "What's today's date?",
            "Give me the copyright line for my mkdocs.yml with the current year.",
            "What time is it?",
        ]
        summary_seen = False
        for prompt in prompts:
            trace = run_agent_turn(graph, store, prompt, thread_id=tid, user_id=uid)
            assert trace["answer"], f"Empty answer on prompt: {prompt}"
            snap = graph.get_state({"configurable": {"thread_id": tid}})
            msgs = snap.values.get("messages", []) if snap and snap.values else []
            assert msgs, "Checkpoint messages should not be empty"
            assert isinstance(
                msgs[0], HumanMessage
            ), f"State must start with HumanMessage after pruning, got {msgs[0].__class__.__name__}"
            if (trace.get("summary") or "").strip():
                summary_seen = True

        assert summary_seen, "Expected summarize_node to populate summary after >8 messages"
    finally:
        conn.close()


def test_notebook_integrity_and_executed_outputs() -> None:
    nb_path = PROJECT_ROOT / "mkdocs_agent_demo.ipynb"
    assert nb_path.exists(), "mkdocs_agent_demo.ipynb must exist at project root"

    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6

    executed_with_output = 0
    errors: list[str] = []
    for idx, cell in enumerate(code_cells):
        outputs = cell.get("outputs", [])
        if outputs:
            executed_with_output += 1
        for out in outputs:
            if out.get("output_type") == "error":
                errors.append(f"Cell {idx}: {out.get('ename')}: {out.get('evalue')}")

    assert executed_with_output >= 6, "Notebook code cells must contain saved execution outputs"
    assert not errors, f"Notebook contains execution errors: {errors}"


def test_fastapi_endpoints() -> None:
    from api import app

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["vectordb"]["distance_metric"] == "cosine"
        assert body["vectordb"]["text_chunks"] > 50
        assert body["vectordb"]["indexed_images"] >= 5

        r_blank = client.post(
            "/chat",
            json={
                "message": "   ",
                "thread_id": "pytest-api-thread",
                "user_id": "pytest-user",
            },
        )
        assert r_blank.status_code == 422

        r_chat = client.post(
            "/chat",
            json={
                "message": "Hi, what can you help me with?",
                "thread_id": "pytest-api-thread",
                "user_id": "pytest-user",
            },
        )
        assert r_chat.status_code == 200
        chat_body = r_chat.json()
        assert isinstance(chat_body["answer"], str) and len(chat_body["answer"]) > 10
        assert isinstance(chat_body["tool_calls"], list)

        r_trace = client.get("/trace/pytest-api-thread")
        assert r_trace.status_code == 200
        trace_body = r_trace.json()
        assert trace_body["thread_id"] == "pytest-api-thread"
        assert len(trace_body["messages"]) >= 2

        r_missing = client.get("/trace/pytest-nonexistent-thread")
        assert r_missing.status_code == 200
        missing_body = r_missing.json()
        assert missing_body["thread_id"] == "pytest-nonexistent-thread"
        assert missing_body["messages"] == []


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(PROJECT_ROOT / "app.py")), default_timeout=120)
    at.run(timeout=120)
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"

    # Verify New Thread button switches thread_id cleanly
    initial_tid = at.session_state["thread_id"]
    new_thread_btn = [b for b in at.sidebar.button if b.label == "New Thread"][0]
    new_thread_btn.click().run(timeout=120)
    assert not at.exception, f"New Thread click raised exception: {at.exception}"
    assert at.session_state["thread_id"] != initial_tid

    # Verify Quick-Test Q3 executes cleanly with no st.error
    q3_btn = [b for b in at.sidebar.button if "Q3:" in b.label][0]
    q3_btn.click().run(timeout=120)
    assert not at.exception, f"Quick-Test Q3 raised exception: {at.exception}"
    assert not at.error, f"Quick-Test Q3 rendered st.error: {[e.value for e in at.error]}"
