"""End-to-end multimodal ingestion pipeline for MkDocs docs + images (Step 5)."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

from PIL import Image

from src.chunking import chunk_user_guide_directory, has_unclosed_code_fence
from src.cleaning import clean_markdown_for_embedding
from src.config import (
    INDEXED_IMG_DIR,
    MKDOCS_DIR,
    MKDOCS_IMG_DIR,
    OUTPUTS_DIR,
    USER_GUIDE_DIR,
    get_runtime_models,
)
from src.embeddings import GeminiMultimodalEmbedder
from src.vectordb import MkDocsVectorDB

INGESTION_REPORT_PATH = OUTPUTS_DIR / "ingestion_report.json"

SUPPORTED_RASTER_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _inspect_user_guide_files(user_guide_dir: Path) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    for md_path in sorted(user_guide_dir.glob("*.md")):
        txt = md_path.read_text(encoding="utf-8")
        # Count headings outside fenced code blocks cleanly
        h1 = h2 = h3 = fences = 0
        in_fence = False
        fence_char = ""
        fence_len = 0
        for line in txt.splitlines():
            if not in_fence:
                fm = re.match(r"^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,})", line)
                if fm:
                    in_fence = True
                    fence_char = fm.group(1)[0]
                    fence_len = len(fm.group(1))
                    fences += 1
                    continue
                if re.match(r"^# ", line):
                    h1 += 1
                elif re.match(r"^## ", line):
                    h2 += 1
                elif re.match(r"^### ", line):
                    h3 += 1
            else:
                if re.match(
                    rf"^[ \t]*(?:>[ \t]*)*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$",
                    line,
                ):
                    in_fence = False

        admonitions = len(
            re.findall(
                r"(?m)^[ \t]*(?:!!!|\?\?\?\+?|>\??[ \t]*(?:\*\*)?(?:NOTE|WARNING|TIP|IMPORTANT|CAUTION|DANGER|EXAMPLE)(?:\*\*)?:)",
                txt,
                re.IGNORECASE,
            )
        )
        html_tags = len(re.findall(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s+[^<>]*?)?/?>", txt))
        inline_links = len(re.findall(r"(?<!!)\[[^\]]+\]\([^)]+\)", txt))
        ref_defs = len(re.findall(r"(?m)^[ \t]*\[[^\]]+\]:[ \t]+\S+", txt))
        img_refs = len(re.findall(r"!\[[^\]]*\]\([^)]+\)", txt)) + len(
            re.findall(r"<img\b[^>]*>", txt, re.IGNORECASE)
        )

        stats.append(
            {
                "file": f"user-guide/{md_path.name}",
                "chars": len(txt),
                "h1": h1,
                "h2": h2,
                "h3": h3,
                "admonitions_or_notes": admonitions,
                "html_tags": html_tags,
                "inline_links": inline_links,
                "ref_link_defs": ref_defs,
                "fenced_code_blocks": fences,
                "image_refs": img_refs,
            }
        )
    return stats


def _scan_image_references(docs_root: Path) -> dict[str, dict[str, Any]]:
    """Scan all MkDocs markdown files for references to files in docs/img/."""
    refs: dict[str, dict[str, Any]] = {}

    def _record(filename: str, alt: str, rel_doc: str) -> None:
        entry = refs.setdefault(filename, {"alt_texts": [], "referenced_in": []})
        if alt and alt not in entry["alt_texts"]:
            entry["alt_texts"].append(alt)
        if rel_doc not in entry["referenced_in"]:
            entry["referenced_in"].append(rel_doc)

    # Scan user-guide first so user-guide references appear first
    md_files = sorted(
        docs_root.rglob("*.md"),
        key=lambda p: (0 if "user-guide" in p.parts else 1, str(p)),
    )
    for md_path in md_files:
        rel_doc = md_path.relative_to(docs_root).as_posix()
        txt = md_path.read_text(encoding="utf-8", errors="ignore")

        for m in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", txt):
            alt = m.group(1).strip()
            target = m.group(2).strip().split()[0]
            fname = Path(target).name
            _record(fname, alt, rel_doc)

        for m in re.finditer(r"<img\b([^>]+)>", txt, re.IGNORECASE):
            attrs = m.group(1)
            src_m = re.search(r"src\s*=\s*['\"]([^'\"]+)['\"]", attrs, re.IGNORECASE)
            alt_m = re.search(r"alt\s*=\s*['\"]([^'\"]*)['\"]", attrs, re.IGNORECASE)
            if src_m:
                fname = Path(src_m.group(1)).name
                alt = alt_m.group(1).strip() if alt_m else ""
                _record(fname, alt, rel_doc)

    return refs


def normalize_mkdocs_images(
    img_dir: Path = MKDOCS_IMG_DIR,
    output_dir: Path = INDEXED_IMG_DIR,
    docs_root: Path = MKDOCS_DIR / "docs",
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Convert all images in mkdocs/docs/img/ into clean PNGs in assets/indexed_img/."""
    import pymupdf  # zero native cairo DLL dependency

    output_dir.mkdir(parents=True, exist_ok=True)
    ref_map = _scan_image_references(docs_root)

    indexed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for src_path in sorted(img_dir.rglob("*")):
        if not src_path.is_file():
            continue
        ext = src_path.suffix.lower()
        out_png = output_dir / f"{src_path.stem}.png"
        rel_out = f"assets/indexed_img/{out_png.name}"

        try:
            if ext in SUPPORTED_RASTER_EXTS:
                with Image.open(src_path) as im:
                    if im.mode not in ("RGB", "RGBA"):
                        im = im.convert("RGBA")
                    im.save(out_png, format="PNG")
                    width, height = im.size
            elif ext == ".ico":
                with Image.open(src_path) as im:
                    # Pick largest available ICO frame
                    sizes = getattr(im.info, "get", lambda *_: None)("sizes") or []
                    if sizes:
                        largest = max(sizes, key=lambda s: s[0] * s[1])
                        im.size = largest  # type: ignore[misc]
                    im = im.convert("RGBA")
                    im.save(out_png, format="PNG")
                    width, height = im.size
            elif ext == ".svg":
                doc = pymupdf.open(str(src_path))
                page = doc[0]
                pix = page.get_pixmap(dpi=200, alpha=False)
                pix.save(str(out_png))
                width, height = pix.width, pix.height
                doc.close()
            else:
                skipped.append(
                    {
                        "source": f"img/{src_path.name}",
                        "reason": f"Unsupported non-image extension '{ext}'",
                    }
                )
                continue

            ref_info = ref_map.get(src_path.name, {})
            alt_texts = ref_info.get("alt_texts", [])
            alt_text = "; ".join(alt_texts) if alt_texts else src_path.stem.replace("-", " ").replace("_", " ").title()
            referenced_in = ", ".join(ref_info.get("referenced_in", [])) or "docs/img (unreferenced)"

            indexed.append(
                {
                    "id": f"image::img_{src_path.stem}",
                    "source": f"img/{src_path.name}",
                    "original_ext": ext,
                    "image_path": rel_out,
                    "abs_path": str(out_png),
                    "width": int(width),
                    "height": int(height),
                    "alt_text": alt_text,
                    "referenced_in": referenced_in,
                }
            )
        except Exception as exc:
            skipped.append(
                {
                    "source": f"img/{src_path.name}",
                    "reason": f"Rasterization/conversion failed: {exc}",
                }
            )

    return indexed, skipped


def _extract_cleaning_examples(user_guide_dir: Path) -> list[dict[str, str]]:
    """Capture real before/after cleaning examples from the MkDocs corpus."""
    examples: list[dict[str, str]] = []

    # 1. Real HTML carousel + <img> alt extraction from choosing-your-theme.md
    theme_md = (user_guide_dir / "choosing-your-theme.md").read_text(encoding="utf-8")
    m_html = re.search(r"<div id=\"mkdocs-theme-images\".*?</div>\s*</div>\s*</div>", theme_md, re.DOTALL)
    if m_html:
        raw_snippet = m_html.group(0).strip()
        examples.append(
            {
                "category": "Raw HTML Tags & Image Alt Preservation",
                "source": "user-guide/choosing-your-theme.md",
                "before": raw_snippet,
                "after": clean_markdown_for_embedding(raw_snippet),
            }
        )

    # 2. Real Markdown link URLs & inline code from writing-your-docs.md
    write_md = (user_guide_dir / "writing-your-docs.md").read_text(encoding="utf-8")
    m_link = re.search(
        r"MkDocs pages must be authored in Markdown.*?(?=\n\n## |\Z)",
        write_md,
        re.DOTALL,
    )
    if m_link:
        raw_snippet = m_link.group(0).strip()[:520]
        # Grab reference defs for those links too
        ref_lines = "\n".join(re.findall(r"(?m)^\[(?:Python-Markdown|md|differences)\]:.*$", write_md))
        if ref_lines:
            raw_snippet = raw_snippet + "\n\n" + ref_lines
        examples.append(
            {
                "category": "Markdown Inline & Reference Link URL Stripping",
                "source": "user-guide/writing-your-docs.md",
                "before": raw_snippet,
                "after": clean_markdown_for_embedding(raw_snippet),
            }
        )

    # 3. Real blockquote NOTE admonition from installation.md (plus standard !!! note verification)
    inst_md = (user_guide_dir / "installation.md").read_text(encoding="utf-8")
    m_note = re.search(r"(?m)^> NOTE:.*?(?=\n\n[^>]|\Z)", inst_md, re.DOTALL)
    if m_note:
        raw_snippet = m_note.group(0).strip()
        examples.append(
            {
                "category": "Blockquote NOTE Admonition & Image Normalization",
                "source": "user-guide/installation.md",
                "before": raw_snippet,
                "after": clean_markdown_for_embedding(raw_snippet),
            }
        )

    # 4. Standard MkDocs `!!! note` admonition + YAML code fence preservation check
    admon_sample = (
        '!!! note "Navigation Order"\n'
        "    Pages listed under `nav:` preserve your exact order.\n\n"
        "```yaml\n"
        "nav:\n"
        "  - Home: index.md\n"
        "  - About: about.md\n"
        "```"
    )
    examples.append(
        {
            "category": "MkDocs `!!! note` Admonition + Protected YAML Code Fence",
            "source": "cleaner verification (standard MkDocs admonition syntax)",
            "before": admon_sample,
            "after": clean_markdown_for_embedding(admon_sample),
        }
    )

    return examples


def run_ingestion(reset: bool = True) -> dict[str, Any]:
    """Run full multimodal ingestion (text + images) and save ingestion_report.json."""
    if not USER_GUIDE_DIR.exists():
        raise FileNotFoundError(
            f"MkDocs user-guide directory not found at {USER_GUIDE_DIR}. "
            "Clone https://github.com/mkdocs/mkdocs.git into ./mkdocs first."
        )

    models = get_runtime_models()
    embedder = GeminiMultimodalEmbedder(
        model=models["embedding_model"],
        dims=int(models.get("embedding_dims", 768)),
    )
    db = MkDocsVectorDB()
    if reset:
        db.reset_collection()

    print("[1/5] Inspecting MkDocs user-guide corpus...")
    file_stats = _inspect_user_guide_files(USER_GUIDE_DIR)

    print("[2/5] Chunking user-guide Markdown files (2-stage hierarchical, code-safe)...")
    chunks = chunk_user_guide_directory(USER_GUIDE_DIR, max_chars=1200, overlap_chars=150)
    chunk_lens = [len(c.cleaned_text) for c in chunks]
    unclosed_raw = sum(1 for c in chunks if has_unclosed_code_fence(c.raw_markdown))
    unclosed_clean = sum(1 for c in chunks if has_unclosed_code_fence(c.cleaned_text))

    per_file_chunks: dict[str, int] = {}
    for c in chunks:
        per_file_chunks[c.source] = per_file_chunks.get(c.source, 0) + 1
    for fs in file_stats:
        fs["chunks"] = per_file_chunks.get(fs["file"], 0)

    print(
        f"      -> {len(chunks)} text chunks | len min={min(chunk_lens)}, "
        f"mean={statistics.mean(chunk_lens):.1f}, median={statistics.median(chunk_lens):.1f}, "
        f"max={max(chunk_lens)} | unclosed_fences={unclosed_raw}"
    )

    print(f"[3/5] Embedding {len(chunks)} text chunks via {embedder.model} ({embedder.dims}-d)...")
    text_ids: list[str] = []
    text_vecs: list[list[float]] = []
    text_docs: list[str] = []
    text_metas: list[dict[str, Any]] = []

    for idx, chunk in enumerate(chunks, start=1):
        vec = embedder.embed_text(chunk.cleaned_text, save=(idx % 20 == 0))
        text_ids.append(chunk.chunk_id)
        text_vecs.append(vec)
        text_docs.append(chunk.cleaned_text)
        text_metas.append(chunk.to_metadata())
        if idx % 25 == 0 or idx == len(chunks):
            print(
                f"      -> Embedded {idx}/{len(chunks)} text chunks "
                f"(api_calls={embedder.api_calls}, cache_hits={embedder.cache_hits})"
            )
    embedder.save_cache()
    db.upsert_items(text_ids, text_vecs, text_docs, text_metas)

    print("[4/5] Normalizing & embedding mkdocs/docs/img/ into unified multimodal collection...")
    indexed_images, skipped_images = normalize_mkdocs_images()
    img_ids: list[str] = []
    img_vecs: list[list[float]] = []
    img_docs: list[str] = []
    img_metas: list[dict[str, Any]] = []

    for img_info in indexed_images:
        vec = embedder.embed_image(img_info["abs_path"], save=True)
        img_ids.append(img_info["id"])
        img_vecs.append(vec)
        img_docs.append(
            f"[Documentation Image: {img_info['source']}] {img_info['alt_text']} "
            f"(referenced in {img_info['referenced_in']})"
        )
        img_metas.append(
            {
                "modality": "image",
                "source": img_info["source"],
                "image_path": img_info["image_path"],
                "alt_text": img_info["alt_text"],
                "referenced_in": img_info["referenced_in"],
                "width": img_info["width"],
                "height": img_info["height"],
            }
        )
        print(
            f"      -> Indexed image {img_info['source']} "
            f"({img_info['width']}x{img_info['height']}) -> {img_info['image_path']}"
        )

    for sk in skipped_images:
        print(f"      -> Skipped {sk['source']}: {sk['reason']}")

    db.upsert_items(img_ids, img_vecs, img_docs, img_metas)
    embedder.save_cache()

    print("[5/5] Verifying L2 norms, Lab Section 13 distance geometry & retrieval quality...")
    nav_query = "How do I add a page to the navigation?"
    geometry = db.verify_distance_geometry(nav_query, embedder=embedder, top_k=5)
    nav_vec = embedder.embed_text(nav_query)
    nav_hits = db.query_text(nav_vec, k=4)

    img_query = "What does the default MkDocs initial site layout look like? Show me any relevant screenshot from the docs."
    img_q_vec = embedder.embed_text(img_query)
    img_all_hits = db.query_images(img_q_vec, k=len(indexed_images), min_sim=-1.0)

    counts = db.count_by_modality()
    cleaning_examples = _extract_cleaning_examples(USER_GUIDE_DIR)

    report = {
        "embedding_model": embedder.model,
        "embedding_dims": embedder.dims,
        "collection_name": db.collection_name,
        "distance_space": db.distance_space(),
        "counts": counts,
        "corpus_files": file_stats,
        "chunk_stats": {
            "total_chunks": len(chunks),
            "min_chars": min(chunk_lens),
            "mean_chars": round(statistics.mean(chunk_lens), 2),
            "median_chars": round(statistics.median(chunk_lens), 2),
            "max_chars": max(chunk_lens),
            "unclosed_fences_raw": unclosed_raw,
            "unclosed_fences_cleaned": unclosed_clean,
        },
        "cleaning_examples": cleaning_examples,
        "indexed_images": [
            {k: v for k, v in item.items() if k != "abs_path"}
            for item in indexed_images
        ],
        "skipped_images": skipped_images,
        "distance_geometry": geometry,
        "quality_gate_1": {
            "nav_query": nav_query,
            "top_hits": [
                {
                    "rank": i + 1,
                    "source": h["source"],
                    "breadcrumb": h["breadcrumb"],
                    "similarity": h["similarity"],
                }
                for i, h in enumerate(nav_hits)
            ],
            "image_query": img_query,
            "top_image_scores": [
                {
                    "rank": i + 1,
                    "source": h["source"],
                    "image_path": h["image_path"],
                    "alt_text": h["alt_text"],
                    "similarity": h["similarity"],
                }
                for i, h in enumerate(img_all_hits[:6])
            ],
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    INGESTION_REPORT_PATH.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved ingestion report to {INGESTION_REPORT_PATH}")
    return report


if __name__ == "__main__":
    rep = run_ingestion(reset=True)
    print("\n=== QUALITY GATE 1 SUMMARY ===")
    print("Collection counts:", rep["counts"], "| space:", rep["distance_space"])
    print("L2 norm stats:", rep["distance_geometry"]["l2_norm_stats"])
    print("Top-1 nav hit:", rep["quality_gate_1"]["top_hits"][0])
    print("Top-3 image scores for layout query:")
    for ih in rep["quality_gate_1"]["top_image_scores"][:3]:
        print(" ", ih)
