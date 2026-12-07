"""Hierarchical, code-block-safe 2-stage Markdown chunker (Deliverable 1).

Stage 1: Split on `#`, `##`, and `###` headings while tracking the full
breadcrumb `[Page Title > H2 > H3]` and strictly ignoring `#` inside fenced
code blocks.
Stage 2: Cap sections at `max_chars` (default 1200) by splitting on paragraph
(`\n\n`) and sentence boundaries with `overlap_chars` (default 150) overlap
while keeping every fenced code block atomic (zero mid-fence splits).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.cleaning import clean_markdown_for_embedding

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_FENCE_OPEN_RE = re.compile(r"^([ \t]*(?:>[ \t]*)*)(`{3,}|~{3,})(.*)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    return bool(
        re.match(
            rf"^[ \t]*(?:>[ \t]*)*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$",
            line,
        )
    )


@dataclass
class TextChunk:
    chunk_id: str
    source: str
    title: str
    section: str
    breadcrumb: str
    chunk_index: int
    cleaned_text: str
    raw_markdown: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "modality": "text",
            "source": self.source,
            "title": self.title,
            "section": self.section,
            "breadcrumb": self.breadcrumb,
            "chunk_index": self.chunk_index,
            "char_len": len(self.cleaned_text),
            "raw_markdown": self.raw_markdown,
        }


def _strip_frontmatter(text: str) -> str:
    return re.sub(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", "", text, flags=re.DOTALL)


def _split_into_sections(raw_md: str, fallback_title: str) -> list[dict[str, str]]:
    """Stage 1: Split Markdown by #, ##, ### while ignoring # inside code fences."""
    text = _strip_frontmatter(raw_md.replace("\r\n", "\n").replace("\r", "\n"))
    lines = text.splitlines()

    sections: list[dict[str, str]] = []
    h1 = fallback_title
    h2 = ""
    h3 = ""

    current_lines: list[str] = []
    current_heading = fallback_title
    current_breadcrumb = fallback_title

    in_fence = False
    fence_char = ""
    fence_len = 0

    def _make_breadcrumb() -> str:
        parts = [p for p in (h1, h2, h3) if p]
        return " > ".join(parts) if parts else fallback_title

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append(
                {
                    "title": h1 or fallback_title,
                    "section": current_heading or (h1 or fallback_title),
                    "breadcrumb": current_breadcrumb,
                    "raw_body": body,
                }
            )

    for line in lines:
        if not in_fence:
            fm = _FENCE_OPEN_RE.match(line)
            if fm:
                in_fence = True
                fence_char = fm.group(2)[0]
                fence_len = len(fm.group(2))
                current_lines.append(line)
                continue

            hm = _HEADING_RE.match(line)
            if hm:
                _flush()
                current_lines = []
                level = len(hm.group(1))
                heading_text = hm.group(2).strip()
                # Strip inline markdown links/code noise from heading breadcrumb cleanly
                heading_clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading_text)
                heading_clean = heading_clean.replace("`", "").strip()

                if level == 1:
                    h1 = heading_clean
                    h2 = ""
                    h3 = ""
                elif level == 2:
                    h2 = heading_clean
                    h3 = ""
                else:
                    h3 = heading_clean

                current_heading = heading_clean
                current_breadcrumb = _make_breadcrumb()
                current_lines.append(line)
                continue

            current_lines.append(line)
        else:
            current_lines.append(line)
            if _is_fence_close(line, fence_char, fence_len):
                in_fence = False
                fence_char = ""
                fence_len = 0

    _flush()
    return sections


def _tokenize_atomic_blocks(section_md: str) -> list[tuple[str, bool]]:
    """Split a section into atomic blocks: (text, is_code_fence).

    Fenced code blocks are NEVER split; prose regions between fences are split
    on double-newline paragraph boundaries.
    """
    lines = section_md.splitlines()
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0

    def _flush_prose() -> None:
        prose = "\n".join(buf).strip()
        if not prose:
            return
        for para in re.split(r"\n{2,}", prose):
            p = para.strip()
            if p:
                blocks.append((p, False))

    for line in lines:
        if not in_fence:
            fm = _FENCE_OPEN_RE.match(line)
            if fm:
                _flush_prose()
                buf = [line]
                in_fence = True
                fence_char = fm.group(2)[0]
                fence_len = len(fm.group(2))
            else:
                buf.append(line)
        else:
            buf.append(line)
            if _is_fence_close(line, fence_char, fence_len):
                blocks.append(("\n".join(buf).strip(), True))
                buf = []
                in_fence = False
                fence_char = ""
                fence_len = 0

    if buf:
        if in_fence:
            blocks.append(("\n".join(buf).strip(), True))
        else:
            _flush_prose()

    return blocks


def _split_long_prose(paragraph: str, limit: int) -> list[str]:
    """Split an oversized non-code paragraph along sentence or line boundaries."""
    if len(paragraph) <= limit:
        return [paragraph]

    # Try sentence splitting first
    sentences = _SENTENCE_SPLIT_RE.split(paragraph)
    if len(sentences) == 1:
        # Fallback to single-newline splitting (e.g. long markdown bullet lists)
        sentences = [s for s in paragraph.splitlines() if s.strip()]

    pieces: list[str] = []
    cur = ""
    for sent in sentences:
        sep = "\n" if ("\n" in paragraph and len(sentences) > 1 and not cur.endswith((".", "!", "?"))) else " "
        candidate = f"{cur}{sep}{sent}".strip() if cur else sent.strip()
        if len(candidate) <= limit:
            cur = candidate
        else:
            if cur:
                pieces.append(cur)
            if len(sent) > limit:
                # Hard word-boundary wrap for pathological long prose lines
                words = sent.split()
                wcur = ""
                for w in words:
                    wcand = f"{wcur} {w}".strip() if wcur else w
                    if len(wcand) <= limit:
                        wcur = wcand
                    else:
                        if wcur:
                            pieces.append(wcur)
                        wcur = w
                cur = wcur
            else:
                cur = sent.strip()
    if cur:
        pieces.append(cur)
    return pieces


def _extract_prose_overlap(blocks: list[tuple[str, bool]], overlap_chars: int) -> str:
    """Return up to `overlap_chars` of trailing non-code text for safe chunk overlap.

    Never slices inside a fenced code block so every chunk keeps balanced fences.
    """
    if overlap_chars <= 0 or not blocks:
        return ""

    # Walk backwards collecting prose blocks only
    trailing_prose: list[str] = []
    total = 0
    for text, is_code in reversed(blocks):
        if is_code:
            break
        trailing_prose.insert(0, text)
        total += len(text)
        if total >= overlap_chars:
            break

    if not trailing_prose:
        return ""

    joined = "\n\n".join(trailing_prose)
    if len(joined) <= overlap_chars:
        return joined

    # Trim cleanly on a sentence or whitespace boundary near the tail
    tail = joined[-overlap_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 20:
        tail = tail[space_idx + 1 :]
    return tail.strip()


def _split_section_with_cap(
    section_md: str,
    breadcrumb_prefix_len: int,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[str]:
    """Stage 2: Pack atomic blocks into chunks <= max_chars with safe prose overlap."""
    effective_limit = max(300, max_chars - breadcrumb_prefix_len)
    if len(section_md) <= effective_limit:
        return [section_md]

    raw_blocks = _tokenize_atomic_blocks(section_md)
    # Expand any oversized prose paragraphs while keeping fenced code atomic
    expanded: list[tuple[str, bool]] = []
    for text, is_code in raw_blocks:
        if is_code or len(text) <= effective_limit:
            expanded.append((text, is_code))
        else:
            for piece in _split_long_prose(text, effective_limit):
                expanded.append((piece, False))

    chunks: list[str] = []
    cur_blocks: list[tuple[str, bool]] = []
    cur_len = 0

    for block_text, is_code in expanded:
        add_len = len(block_text) + (2 if cur_blocks else 0)
        if cur_blocks and (cur_len + add_len > effective_limit):
            chunks.append("\n\n".join(b for b, _ in cur_blocks).strip())
            overlap_str = _extract_prose_overlap(cur_blocks, overlap_chars)
            cur_blocks = []
            cur_len = 0
            # Only prepend overlap if it fits with the upcoming block (or block is code)
            if overlap_str and (
                len(overlap_str) + 2 + len(block_text) <= effective_limit or is_code
            ):
                cur_blocks.append((overlap_str, False))
                cur_len = len(overlap_str)

        cur_blocks.append((block_text, is_code))
        cur_len += len(block_text) + (2 if len(cur_blocks) > 1 else 0)

    if cur_blocks:
        chunks.append("\n\n".join(b for b, _ in cur_blocks).strip())

    return chunks


def has_unclosed_code_fence(text: str) -> bool:
    """Return True if a chunk contains an odd/unbalanced code fence."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        if not in_fence:
            fm = _FENCE_OPEN_RE.match(line)
            if fm:
                in_fence = True
                fence_char = fm.group(2)[0]
                fence_len = len(fm.group(2))
        else:
            if _is_fence_close(line, fence_char, fence_len):
                in_fence = False
                fence_char = ""
                fence_len = 0
    return in_fence


def chunk_markdown_document(
    raw_md: str,
    source: str,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[TextChunk]:
    """Chunk a single Markdown document using the 2-stage hierarchical strategy."""
    fallback_title = Path(source).stem.replace("-", " ").replace("_", " ").title()
    sections = _split_into_sections(raw_md, fallback_title=fallback_title)

    results: list[TextChunk] = []
    chunk_idx = 0
    source_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", source).strip("_")

    for sec in sections:
        raw_body = sec["raw_body"]
        # Skip heading-only container sections (e.g. `# Title` immediately followed by `## Sub`)
        body_without_heading = _HEADING_RE.sub("", raw_body, count=1).strip()
        if not body_without_heading:
            continue

        breadcrumb = sec["breadcrumb"]
        prefix = f"[{breadcrumb}]\n"

        sub_bodies = _split_section_with_cap(
            raw_body,
            breadcrumb_prefix_len=len(prefix),
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

        for sub_raw in sub_bodies:
            cleaned_body = clean_markdown_for_embedding(sub_raw)
            # Skip chunks whose cleaned content has nothing beyond headings/whitespace
            cleaned_no_hdr = _HEADING_RE.sub("", cleaned_body).strip()
            if not cleaned_no_hdr:
                continue

            full_cleaned = f"{prefix}{cleaned_body}"
            full_raw = f"{prefix}{sub_raw}"

            results.append(
                TextChunk(
                    chunk_id=f"text::{source_slug}::{chunk_idx:04d}",
                    source=source,
                    title=sec["title"],
                    section=sec["section"],
                    breadcrumb=breadcrumb,
                    chunk_index=chunk_idx,
                    cleaned_text=full_cleaned,
                    raw_markdown=full_raw,
                )
            )
            chunk_idx += 1

    return results


def chunk_user_guide_directory(
    user_guide_dir: Path,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[TextChunk]:
    """Chunk all `*.md` files inside `mkdocs/docs/user-guide/`."""
    all_chunks: list[TextChunk] = []
    for md_path in sorted(user_guide_dir.glob("*.md")):
        source = f"user-guide/{md_path.name}"
        raw_md = md_path.read_text(encoding="utf-8")
        doc_chunks = chunk_markdown_document(
            raw_md=raw_md,
            source=source,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        all_chunks.extend(doc_chunks)
    return all_chunks
