# MkDocs Guide Agent — Agentic Multimodal RAG

> **Architecture:** LangGraph (`StateGraph` + `SqliteSaver` + `InMemoryStore`) · Persistent ChromaDB (`hnsw:space="cosine"`) · Native Google Gemini Developer API (`gemini-embedding-2` 768-d multimodal embeddings + `gemini-3.5-flash-lite`)

An end-to-end **Agentic Multimodal Retrieval-Augmented Generation (RAG)** system indexed over the official **MkDocs** User Guide (`mkdocs/docs/user-guide/*.md`) and documentation screenshots (`mkdocs/docs/img/*`). The agent combines code-safe hierarchical Markdown chunking, dual-view cleaning, unified cross-modal text+image embeddings in a single cosine ChromaDB collection, persistent SQLite checkpoints, cross-thread long-term user memory, rolling summarization, a Jupyter walkthrough notebook with saved inline outputs, a FastAPI REST backend, and a Streamlit interactive UI.

---

## Repository Map & 3-Command Quickstart

```text
.
├── src/
│   ├── config.py           # Secret loading (access_token / .env), paths, dynamic Gemini model discovery & locking
│   ├── cleaning.py         # Dual-view code-safe Markdown cleaner
│   ├── chunking.py         # 2-stage hierarchical code-block-safe chunker
│   ├── embeddings.py       # Cached, paced, unit-normalized gemini-embedding-2 wrapper
│   ├── vectordb.py         # Persistent ChromaDB (hnsw:space="cosine") + Lab Sec. 13 geometry check
│   ├── ingest.py           # End-to-end text + image (.png/.ico/.svg via PyMuPDF+Pillow) ingestion pipeline
│   ├── tools.py            # @tool search_mkdocs_docs & @tool get_time
│   └── agent.py            # Full Lab Sec. 10 LangGraph harness + SqliteSaver + InMemoryStore
├── evaluate.py             # Automated 7-query evaluation & artifact capture
├── mkdocs_agent_demo.ipynb # Executed walkthrough notebook (17 cells, 0 errors, 3 inline PNGs)
├── api.py                  # Bonus 2A: FastAPI backend (/health, /chat, /trace/{thread_id})
├── app.py                  # Bonus 2B: Streamlit interactive chat UI with traces & inline screenshots
├── tests/test_pipeline.py  # Automated pytest suite (7/7 passing)
├── assets/
│   ├── agent_graph.png     # Exported LangGraph architecture diagram
│   └── indexed_img/        # Normalized PNG documentation screenshots (11 assets)
├── outputs/                # Real verified ingestion_report.json, d5_retrieval_contexts.md, d7_agent_traces.md
├── requirements.txt
└── .env.example
```

### API Key Setup (Free-Tier Gemini Developer API)
Place your Google AI Studio free-tier key in **either** gitignored location (never commit secrets):
- **Option A (`.env`):** Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_key_here`.
- **Option B (`access_token`):** Write your raw key (single line, UTF-8) into a local gitignored `access_token` file (highest priority in `src/config.py`).

### 3-Command Local Startup
```bash
# 1. Create venv, install dependencies, clone MkDocs, and build the multimodal ChromaDB index
python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt
# macOS/Linux: source .venv/bin/activate
git clone --depth 1 https://github.com/mkdocs/mkdocs.git ./mkdocs && python -m src.ingest

# 2. Launch the Streamlit interactive UI (Bonus 2B)
streamlit run app.py

# 3. Launch the FastAPI REST server (Bonus 2A) OR open the executed demo notebook
uvicorn api:app --reload
# jupyter notebook mkdocs_agent_demo.ipynb
```

---

## Chunking Method & Why

Implemented in `src/chunking.py` using a **2-stage hierarchical, code-block-safe strategy** over all 9 Markdown files in `mkdocs/docs/user-guide/*.md`:

1. **Stage 1 (Structural Header Split):** Parses documents line-by-line on `#`, `##`, and `###` headings while tracking the full breadcrumb `[Page Title > H2 > H3]` and **strictly ignoring `#` comments inside fenced code blocks** (including 4/8-space list-indented fences and blockquoted `> ```yaml` fences).
2. **Stage 2 (Size Cap + Safe Overlap):** Caps any section exceeding `1200` characters by tokenizing it into **atomic blocks** (fenced code blocks are never split mid-fence) and splitting long prose on paragraph (`\n\n`) and sentence boundaries with `150` characters of trailing **non-code prose overlap**. Every chunk is prefixed with `[Page Title > Section Path]\n` and carries `modality="text"`, `source`, `title`, `section`, `breadcrumb`, `chunk_index`, `char_len`, and `raw_markdown` metadata.

### Real Corpus & Chunking Statistics (`outputs/ingestion_report.json`)

| Source File | Chars | H1 / H2 / H3 | Code Fences | Inline Links | HTML Tags | Chunks |
|---|---:|---:|---:|---:|---:|---:|
| `user-guide/choosing-your-theme.md` | 8,672 | 1 / 3 / 0 | 6 | 2 | 10 | 10 |
| `user-guide/cli.md` | 159 | 1 / 0 / 0 | 0 | 0 | 0 | 1 |
| `user-guide/configuration.md` | 43,559 | 1 / 9 / 32 | 59 | 26 | 12 | 65 |
| `user-guide/customizing-your-theme.md` | 8,308 | 1 / 2 / 2 | 9 | 2 | 5 | 11 |
| `user-guide/deploying-your-docs.md` | 9,434 | 1 / 5 / 3 | 7 | 1 | 0 | 14 |
| `user-guide/installation.md` | 3,229 | 1 / 2 / 2 | 7 | 1 | 0 | 6 |
| `user-guide/localizing-your-theme.md` | 1,993 | 1 / 4 / 0 | 2 | 2 | 0 | 5 |
| `user-guide/README.md` | 743 | 1 / 0 / 0 | 0 | 8 | 0 | 1 |
| `user-guide/writing-your-docs.md` | 19,338 | 1 / 2 / 6 | 24 | 11 | 2 | 23 |
| **Total** | **95,435** | **9 / 27 / 45** | **114** | **53** | **29** | **136** |

- **Chunk Length Distribution:** `136` chunks · Min = `67` chars · Mean = `733.59` chars · Median = `760.5` chars · Max = `1199` chars
- **Code-Fence Integrity:** **`0`** unclosed code fences across all `136` raw chunks and `136` cleaned chunks.

### Why This Beats Naive `## ` Splitting
- Naive `## ` splitting creates massive `10,000+` character mega-chunks in `configuration.md` (diluting specific settings like `### copyright` or `### nav` into noisy average vectors) and accidentally splits on `# YAML comments` inside code blocks.
- Fixed-size character slicing without atomic fence protection cuts `mkdocs.yml` blocks in half, causing the LLM to hallucinate broken YAML indentation. Prepending `[Configuration > Project information > copyright]` ensures even a short `165`-character section retrieves at `cosine = 0.7508` as rank #1.

---

## Chunk Cleaning & Why (Dual-View Architecture)

Implemented in `src/cleaning.py` (`clean_markdown_for_embedding`):
- **Dual-View Design:** We embed `cleaned_text` so embedding vectors focus purely on technical semantics rather than Bootstrap `<div>` attributes or URL paths, while storing untouched `raw_markdown` in ChromaDB metadata so `search_mkdocs_docs` hands the LLM exact, uncorrupted YAML/CLI syntax.
- **Protection-First Pipeline:** Fenced code blocks (```` ```...``` ````) and inline code spans (`` `...` ``) are stashed behind unique placeholders *before* stripping YAML frontmatter, HTML comments (`<!-- ... -->`), raw HTML tags (while extracting `<img alt="...">` as `[Image: ...]`), inline & reference link URLs, Markdown attribute lists (`{: ... }`), and normalizing admonitions (`!!! note` / `??? warning` and `> NOTE:` blockquotes), then restored byte-for-byte.

### Real Before / After Cleaning Diffs

#### 1. Raw HTML Carousel & `<img>` Alt Preservation (`user-guide/choosing-your-theme.md`)
**Before:**
```html
<div id="mkdocs-theme-images" class="carousel slide carousel-fade" data-bs-ride="carousel">
  <div class="carousel-inner">
    <div class="carousel-item active">
      <img src="../../img/mkdocs_theme_light_mode.png" class="d-block w-100" alt="MkDocs theme in light mode">
    </div>
    <div class="carousel-item">
      <img src="../../img/mkdocs_theme_dark_mode.png" class="d-block w-100" alt="MkDocs theme in dark mode">
    </div>
  </div>
</div>
```
**After (Embedded View):**
```text
[Image: MkDocs theme in light mode]

      [Image: MkDocs theme in dark mode]
```

#### 2. Blockquote Admonition & Image Normalization (`user-guide/installation.md`)
**Before:**
```markdown
> NOTE:
> If you are installing Python on Windows, be sure to check the box to have
> Python added to your PATH if the installer offers such an option (it's
> normally off by default).
>
> ![Add Python to PATH](../img/win-py-install.png)
```
**After (Embedded View):**
```text
Note:
If you are installing Python on Windows, be sure to check the box to have
Python added to your PATH if the installer offers such an option (it's
normally off by default).

[Image: Add Python to PATH]
```

#### 3. Inline Markdown Link URL Stripping (`user-guide/writing-your-docs.md`)
**Before:**
```markdown
### Configure Pages and Navigation

The [nav](configuration.md#nav) configuration setting in your `mkdocs.yml` file
defines which pages are included in the global site navigation menu as well as
the structure of that menu. If not provided, the navigation will be
automatically created by discovering all the Markdown files in the
[documentation directory](configuration.md#docs_dir).
```
**After (Embedded View):**
```text
### Configure Pages and Navigation

The nav configuration setting in your `mkdocs.yml` file
defines which pages are included in the global site navigation menu as well as
the structure of that menu. If not provided, the navigation will be
automatically created by discovering all the Markdown files in the
documentation directory.
```

#### 4. Standard MkDocs `!!! note` Admonition + Protected YAML Fence (Unit Verified)
**Before:**
````markdown
!!! note "Navigation Order"
    Pages listed under `nav:` preserve your exact order.

```yaml
nav:
  - Home: index.md
  - About: about.md
```
````
**After (Embedded View):**
````markdown
Note (Navigation Order): Pages listed under `nav:` preserve your exact order.

```yaml
nav:
  - Home: index.md
  - About: about.md
```
````

---

## Embedding Model

- **Locked Model:** `gemini-embedding-2` via the native Google GenAI SDK (`google-genai`), Matryoshka truncated to **`768` dimensions** (`output_dimensionality=768`).
- **API Subtleties Enforced in `src/embeddings.py`:**
  1. Never passes `task_type` (incompatible with `gemini-embedding-2` multimodal calls).
  2. Sends strictly **one item per `embed_content` call** (multi-item lists in `gemini-embedding-2` fuse into a single multimodal embedding rather than returning batch vectors).
  3. Caches every vector by SHA-256 hash in `.cache/embeddings_cache.json`, paces uncached calls (`0.65s`), applies exponential backoff on 429/503, and enforces unit L2 normalization (`‖v‖₂ = 1.0000`).

### Architecture Comparison: Unified `gemini-embedding-2` vs. Dual-Space (`gemini-embedding-001` + `CLIP ViT-B/32`)

| Dimension | Unified `gemini-embedding-2` (Our Choice) | Dual-Space (`gemini-embedding-001` + `CLIP ViT-B/32`) |
|---|---|---|
| **Embedding Space** | Single shared 768-d cosine manifold for both Markdown text & PNG bytes | Two disjoint vector spaces (768-d text + 512-d vision) requiring separate collections & score fusion |
| **Local Footprint** | 0 GB local model weights; runs remotely via free-tier Gemini API | Requires ~600 MB–1.5 GB local PyTorch/OpenCLIP weights & CPU/GPU inference |
| **Cross-Modal Queries** | One query vector searches text chunks + screenshots natively in one ChromaDB collection | Requires encoding every query twice (text encoder + CLIP text tower) and normalizing disparate score scales |
| **OCR / Text in Screenshots** | Strong visual-text alignment (recognizes MkDocs UI labels inside PNGs directly) | CLIP ViT-B/32 (224×224 patches) blurs small UI text in wide documentation screenshots |

---

## Vector DB & Distance Metric

- **Vector Store:** Persistent ChromaDB (`chromadb.PersistentClient(path="./chroma_db")`), collection `mkdocs_multimodal` (`147` total items: `136` text chunks + `11` indexed documentation images).
- **Distance Metric:** Explicitly configured `metadata={"hnsw:space": "cosine"}` (overriding ChromaDB's default `l2`, per Lab Section 13), reporting cosine similarity as `sim = 1.0 - distance`.

### Lab Section 13 Empirical Geometry Verification (`outputs/ingestion_report.json`)
- **Stored Text Vector L2 Norms (`n = 136`):** `min = 0.999999`, `mean = 1.000000`, `max = 1.000001` · Query norm = `1.000000`
- **Rank Identity (Top-5):** `Cos == Dot: True` · `Cos == L2: True` · `Cos == L1: True`
- **Empirical Identity Errors:** `max |dot - cos| = 0.000001` · `max |L2² - (2 - 2·cos)| = 0.000001`

Query: `"How do I add a page to the navigation?"`

| Rank | Source | Breadcrumb | Cosine | Dot | $L_2$ | $L_2^2$ | $2 - 2\cos(\theta)$ | $L_1$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `user-guide/writing-your-docs.md` | Writing your docs > File layout > Configure Pages and Navigation | `0.769858` | `0.769858` | `0.678443` | `0.460285` | `0.460285` | `14.857` |
| 2 | `user-guide/configuration.md` | Configuration > Documentation layout > nav | `0.736261` | `0.736262` | `0.726276` | `0.527478` | `0.527477` | `15.944` |
| 3 | `user-guide/writing-your-docs.md` | Writing your docs > File layout > Configure Pages and Navigation | `0.724773` | `0.724773` | `0.741926` | `0.550455` | `0.550454` | `16.323` |
| 4 | `user-guide/writing-your-docs.md` | Writing your docs > File layout > Configure Pages and Navigation | `0.707421` | `0.707421` | `0.764956` | `0.585158` | `0.585158` | `16.696` |
| 5 | `user-guide/configuration.md` | Configuration > Documentation layout > nav | `0.696838` | `0.696839` | `0.778668` | `0.606324` | `0.606324` | `17.195` |

---

## Sample Questions & Retrieved Vector DB Contexts

Full raw chunks are saved in [`outputs/d5_retrieval_contexts.md`](outputs/d5_retrieval_contexts.md) (`min_sim >= 0.40` calibrated for cross-modal image retrieval):

| ID | Routing Category | Query | Top Retrieved Text Chunks (Source · Breadcrumb · Cosine) | Matched Images (`docs/img/`) |
|---|---|---|---|---|
| **Q1** | **Docs only (Verbatim Mandatory)** | `"How do I add a page to the navigation?"` | 1. `writing-your-docs.md` · *Configure Pages and Navigation* (`0.7699`)<br>2. `configuration.md` · *Documentation layout > nav* (`0.7363`)<br>3. `writing-your-docs.md` · *Configure Pages and Navigation* (`0.7248`)<br>4. `writing-your-docs.md` · *Configure Pages and Navigation* (`0.7074`) | `img/multipage.png` (`0.4228`), `img/screenshot.png` (`0.4053`) |
| **Q2** | **Docs only (Theming)** | `"How do I customize a built-in theme or override template blocks in MkDocs?"` | 1. `customizing-your-theme.md` · *Overriding Template Blocks* (`0.8281`)<br>2. `customizing-your-theme.md` · *Overriding Template Blocks* (`0.8162`)<br>3. `customizing-your-theme.md` · *Overriding Template Blocks* (`0.7895`)<br>4. `customizing-your-theme.md` · *Overriding Template Blocks* (`0.7519`) | `img/readthedocs.png` (`0.4542`), `img/mkdocs_theme_dark_mode.png` (`0.4393`) |
| **Q3** | **Time only (Verbatim Mandatory)** | `"What's today's date?"` | 1. `configuration.md` · *Special YAML tags* (`0.5695`) — *low-relevance distractor; agent correctly bypasses RAG & calls `get_time`!* | None above `0.40` |
| **Q4** | **Both tools (Verbatim Mandatory)** | `"Give me the `copyright` line for my mkdocs.yml with the current year."` | 1. `configuration.md` · *Project information > copyright* (`0.7508`)<br>2. `configuration.md` · *Configuration Inheritance* (`0.6330`)<br>3. `configuration.md` · *Special YAML tags* (`0.6324`)<br>4. `writing-your-docs.md` · *Configure Pages and Navigation* (`0.6317`) | `img/mkdocs_theme_dark_mode.png` (`0.4024`) |
| **Q5** | **No tool (Verbatim Mandatory)** | `"Hi, what can you help me with?"` | 1. `README.md` · *User Guide* (`0.6136`) — *agent correctly skips all tools (0 calls).* | None above `0.40` |
| **Q6** | **Bonus 1 (Multimodal Image Search)** | `"What does the default MkDocs initial site layout look like? Show me any relevant screenshot from the docs."` | 1. `writing-your-docs.md` · *Configure Pages and Navigation* (`0.7387`)<br>2. `writing-your-docs.md` · *File layout* (`0.7351`)<br>3. `writing-your-docs.md` · *File layout* (`0.7086`)<br>4. `choosing-your-theme.md` · *mkdocs* (`0.7064`) | **`img/readthedocs.png` (`0.5150`)**, **`img/screenshot.png` (`0.5093`)** |
| **Q7** | **Cross-Thread Memory + Tool Chaining** | Turn 1 (`mem-1`): `"Hi, I live in Cairo and I'm building an MkDocs documentation site."`<br>Turn 2 (`mem-2`): `"What time is it where I live?"` | Uses `InMemoryStore` (`("memories", "ahmed")`) rather than ChromaDB, chaining remembered city `Cairo` into `get_time("Africa/Cairo")`. | N/A |

---

## LangGraph Agent & Graph Image

Implemented in `src/agent.py` + `src/tools.py`, following the full **Lab Section 10** architecture:

![Agent Graph](assets/agent_graph.png)

- **State Schema:** `class AgentState(MessagesState): summary: str`
- **Nodes & Heterogeneous Model Routing:**
  - `remember` (helper model: `gemini-3.5-flash-lite`) — extracts lasting user facts into `InMemoryStore` under `("memories", user_id)` or skips on `NONE`.
  - `agent` (main model: `gemini-3.5-flash-lite` with dynamic fallback chain `gemini-3.8-flash` → `gemini-4-hydrogen` → `gemini-3.5-flash` → `gemini-3.5-flash-lite` and RPM/RPD resilience) — bound to `[search_mkdocs_docs, get_time]`, injecting `SYSTEM_PROMPT`, retrieved long-term facts, and rolling `summary`.
  - `tools` (`ToolNode([search_mkdocs_docs, get_time], handle_tool_errors=True)`).
  - `summarize` (helper model) — triggers whenever `len(messages) > 8`, updates `summary`, and prunes older messages via `RemoveMessage`.
- **Persistence:** `SqliteSaver` (`state_db/checkpoints.sqlite`) for thread-level checkpointing + `InMemoryStore` for cross-thread user memory.
- **Trace Streaming:** `run_agent_turn` streams node updates (`stream_mode="updates"`) so every tool call, argument, and retrieved image is captured even when `summarize` prunes earlier messages within the same turn.

---

## Executed Agent Traces (`7/7` Gates Passed)

Full verbatim traces are recorded in [`outputs/d7_agent_traces.md`](outputs/d7_agent_traces.md). Summary of live execution:

1. **Q1 (`Docs only — Verbatim Mandatory`) — [PASS]**
   - **Tools Called:** `search_mkdocs_docs({"query": "add page to navigation nav mkdocs.yml"})` (`get_time` NOT called)
   - **Answer Excerpt:** Explains both automatic discovery in `docs_dir` and explicit `nav:` YAML configuration (`- Home: index.md`, `- About: about.md`, `- FAQ: faq.md`, nested sub-sections), citing `user-guide/writing-your-docs.md` and `user-guide/configuration.md`.
2. **Q2 (`Docs only — Theming & Customization`) — [PASS]**
   - **Tools Called:** `search_mkdocs_docs({"query": "custom_dir override template blocks custom theme"})`, `search_mkdocs_docs({"query": "custom_dir configuration mkdocs.yml theme"})`
   - **Answer Excerpt:** Walks through `theme.custom_dir: custom_theme/`, overriding blocks in `main.html` (`{% extends "base.html" %}` + `{% block htmltitle %}`), lists all 14 built-in template blocks (`site_meta` through `footer`), and cites `user-guide/customizing-your-theme.md`.
3. **Q3 (`Time only — Verbatim Mandatory`) — [PASS]**
   - **Tools Called:** `get_time({"timezone": "UTC"})` (`search_mkdocs_docs` NOT called)
   - **Answer:** `Today's date is Monday, December 7, 2026.`
4. **Q4 (`Both tools — Verbatim Mandatory`) — [PASS]**
   - **Tools Called:** `get_time({"timezone": "UTC"})` **AND** `search_mkdocs_docs({"query": "copyright"})`
   - **Answer:** Cites `user-guide/configuration.md` and outputs exact YAML with the live current year (`2026`):

     ```yaml
     copyright: Copyright &copy; 2026 Your Name
     ```

5. **Q5 (`No tool — Verbatim Mandatory`) — [PASS]**
   - **Tools Called:** `None (0 tool calls)`
   - **Answer Excerpt:** Concise capability overview covering `mkdocs.yml`, Markdown authoring, themes/`custom_dir`, CLI & deployment, and timezone-aware date/time queries.
6. **Q6 (`Bonus 1 — Multimodal Image Search`) — [PASS]**
   - **Tools Called:** `search_mkdocs_docs({"query": "default site layout screenshot initial site layout"})`, `search_mkdocs_docs({"query": "getting-started layout screenshot"})`
   - **Matched Images:** `assets/indexed_img/screenshot.png` (`cosine = 0.4399`), `assets/indexed_img/readthedocs.png` (`cosine = 0.4373`), `assets/indexed_img/search.png` (`cosine = 0.4302`), `assets/indexed_img/multipage.png` (`cosine = 0.4295`)
   - **Answer Excerpt:** Describes the default `mkdocs` layout and faithfully cites `Source: img/screenshot.png`, `Image Path: assets/indexed_img/screenshot.png`, and alt text `"Screenshot; The MkDocs live server"`.
7. **Q7 (`Cross-Thread Long-Term Memory + Tool Chaining`) — [PASS]**
   - **Turn 1 (`thread_id="mem-1"`, `user_id="ahmed"`):** `0` tool calls · `remember` node persisted `["User lives in Cairo and is building an MkDocs documentation site."]`.
   - **Turn 2 (`thread_id="mem-2"`, `user_id="ahmed"`):** On a brand-new thread, recalled Cairo from `InMemoryStore` and invoked `get_time({"timezone": "Africa/Cairo"})` → `It is currently 1:28 PM (EET) on Monday, December 7, 2026, in Cairo.`

---

## Bonus 1 — Multimodal Image Retrieval (`mkdocs/docs/img/`)

All files in `mkdocs/docs/img/` were normalized OS-portably (zero native `cairo` DLL dependencies):

- **10 `.png` files** converted/verified via `Pillow` (`color_mode_toggle_menu.png`, `initial-layout.png`, `mkdocs_theme_dark_mode.png`, `mkdocs_theme_light_mode.png`, `multipage.png`, `readthedocs.png`, `screenshot.png`, `search.png`, `site-name.png`, `win-py-install.png`).
- **1 `.svg` diagram** (`plugin-events.svg`) rasterized cleanly at `200 DPI` (`1464×4962`) via `PyMuPDF` (`pymupdf`) to `assets/indexed_img/plugin-events.png`.
- **1 non-image file** (`plugin-events.py`) cleanly logged and skipped.
- Every PNG's raw bytes were embedded directly by `gemini-embedding-2` (768-d) into the same `mkdocs_multimodal` collection (`modality="image"`), with `alt_text` and `referenced_in` metadata automatically scraped from `mkdocs/docs/**/*.md`.

**Top Retrieved Screenshot Preview on Q6 (`img/screenshot.png`, `cosine = 0.5093` on full query):**

![MkDocs Live Server Screenshot](assets/indexed_img/screenshot.png)

---

## Bonus 2 — Running Applications (FastAPI & Streamlit)

1. **FastAPI REST Backend (`api.py`):**
   - Run: `uvicorn api:app --reload`
   - `GET /health` — returns active models, collection name (`mkdocs_multimodal`), `distance_metric: "cosine"`, `text_chunks: 136`, and `indexed_images: 11`.
   - `POST /chat` — accepts `{"message", "thread_id", "user_id"}` and returns `{"answer", "tool_calls", "retrieved_images", "memories"}`.
   - `GET /trace/{thread_id}` — reads the persisted `SqliteSaver` checkpoint history for `thread_id`.
2. **Streamlit Interactive Chat UI (`app.py`):**
   - Run: `streamlit run app.py`
   - Sidebar with `thread_id` & `user_id` selectors, **New Thread** button, Vector DB stats (`136` chunks, `11` images, `hnsw:space="cosine"`), live **Long-Term Memory** viewer, and one-click Quick-Test buttons (`Q1`, `Q3`, `Q4`, `Q5`, `Q6`).
   - Expandable **"Agent Trace & Retrieved Context"** drawer under every assistant reply plus automatic inline `st.image(...)` display for any retrieved documentation screenshots.

---

## Verification Summary

- **Ingestion (Quality Gate 1):** `136` text chunks (`0` unclosed code fences), `11` indexed images, mean L2 norm `1.000000`, `cos == dot == L2` top-5 identical.
- **Agent Evaluation (`evaluate.py`):** **`7/7` gates PASSED** (all 4 verbatim mandatory routing questions + theming + multimodal screenshot + cross-thread memory).
- **Demo Notebook (`mkdocs_agent_demo.ipynb`):** `17` cells (`9` code cells), all executed cleanly with **0 errors** and **3 inline PNG outputs** saved for GitHub rendering.
- **Automated Test Suite (`pytest -v tests/test_pipeline.py`):** **`7/7` tests PASSED** (cleaning, chunking, Vector DB cosine/norms/multimodal, tools, notebook integrity, FastAPI `TestClient`, Streamlit `AppTest`).