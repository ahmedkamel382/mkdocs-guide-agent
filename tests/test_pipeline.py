"""Automated pytest verification suite for the MkDocs Guide Agent (Step 10)."""

from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np
from fastapi.testclient import TestClient

from src.chunking import chunk_markdown_document, has_unclosed_code_fence
from src.cleaning import clean_markdown_for_embedding
from src.config import PROJECT_ROOT
from src.tools import get_time, search_mkdocs_docs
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

    bad_tz = get_time.invoke({"timezone": "Invalid/Mars_City"})
    assert "Error" in bad_tz or "Unknown timezone" in bad_tz

    docs_out = search_mkdocs_docs.invoke({"query": "navigation"})
    assert "[Retrieved MkDocs Documentation Chunks]" in docs_out
    assert "nav" in docs_out.lower()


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


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(PROJECT_ROOT / "app.py")), default_timeout=60)
    at.run(timeout=60)
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
