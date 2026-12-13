"""Dual-view Markdown cleaning for clean semantic embeddings.

We embed ``cleaned_text`` to keep vector geometry free of HTML tags, URL noise,
and admonition boilerplate, while storing untouched ``raw_markdown`` in ChromaDB
metadata so the LLM renders exact YAML/CLI syntax.
"""

from __future__ import annotations

import re

# Matches fenced code blocks delimited by ``` or ~~~ (including indented or blockquoted).
_FENCED_CODE_RE = re.compile(
    r"(^|\n)([ \t]*(?:>[ \t]*)*)(`{3,}|~{3,})([^\n]*)\n(.*?)\n[ \t]*(?:>[ \t]*)*\3[ \t]*(?=\n|$)",
    re.DOTALL,
)

# Matches inline code spans like `foo` or ``foo `bar` ``.
_INLINE_CODE_RE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1")

# YAML frontmatter strictly at the very start of a document.
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)

# HTML comments <!-- ... -->
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# HTML <img ... alt="..." ...> tags — preserve semantic alt text before stripping tags.
_HTML_IMG_ALT_RE = re.compile(
    r"<img\b[^>]*\balt\s*=\s*['\"]([^'\"]+)['\"][^>]*/?>",
    re.IGNORECASE,
)

# Angle-bracket autolinks <https://...> or <mailto:...>
_AUTOLINK_RE = re.compile(r"<(?:https?://|mailto:)[^>]+>", re.IGNORECASE)

# Raw HTML tags (opening, closing, self-closing).
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s+[^<>]*?)?/?>")

# Markdown image syntax ![alt](url "optional title")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")

# Markdown inline link [anchor text](url "optional title")
_MD_INLINE_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]+\)")

# Markdown reference-style link usage [anchor text][ref] or [anchor text][]
_MD_REF_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\[[^\]]*\]")

# Standalone Markdown reference link definition lines: [id]: https://...
_MD_REF_DEF_RE = re.compile(
    r"(?m)^[ \t]*\[[^\]]+\]:[ \t]+\S+(?:[ \t]+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?[ \t]*$"
)

# Python-Markdown / MkDocs attribute lists: {: #id .class key="val" }
_ATTR_LIST_RE = re.compile(r"\{:[^}\n]+\}")


def _normalize_admonitions(text: str) -> str:
    """Normalize both MkDocs `!!!`/`???` admonitions and `> NOTE:` blockquotes."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    admon_header_re = re.compile(
        r'^[ \t]*(?:!!!|\?\?\?\+?)[ \t]+([a-zA-Z_-]+)(?:[ \t]+"([^"]*)")?[ \t]*$'
    )
    bq_admon_re = re.compile(
        r"^[ \t]*>\??[ \t]*(?:\*\*)?(NOTE|WARNING|TIP|IMPORTANT|CAUTION|DANGER|EXAMPLE)(?:\*\*)?:[ \t]*(.*)$",
        re.IGNORECASE,
    )

    while i < n:
        line = lines[i]
        m = admon_header_re.match(line)
        if m:
            kind = m.group(1).replace("-", " ").replace("_", " ").title()
            title = (m.group(2) or "").strip()
            prefix = f"{kind} ({title}):" if title else f"{kind}:"
            body_lines: list[str] = []
            i += 1
            while i < n:
                nxt = lines[i]
                if nxt.startswith("    ") or nxt.startswith("\t"):
                    dedented = nxt[4:] if nxt.startswith("    ") else nxt[1:]
                    body_lines.append(dedented)
                    i += 1
                elif nxt.strip() == "":
                    # Keep blank line only if another indented line follows
                    if i + 1 < n and (
                        lines[i + 1].startswith("    ")
                        or lines[i + 1].startswith("\t")
                    ):
                        body_lines.append("")
                        i += 1
                    else:
                        break
                else:
                    break
            body = "\n".join(body_lines).strip()
            if body:
                out.append(f"{prefix} {body}" if "\n" not in body else f"{prefix}\n{body}")
            else:
                out.append(prefix)
            continue

        bm = bq_admon_re.match(line)
        if bm:
            kind = bm.group(1).title()
            rest = bm.group(2).strip()
            bq_lines: list[str] = [rest] if rest else []
            i += 1
            while i < n and re.match(r"^[ \t]*>", lines[i]):
                stripped_bq = re.sub(r"^[ \t]*>[ \t]?", "", lines[i])
                bq_lines.append(stripped_bq)
                i += 1
            body = "\n".join(bq_lines).strip()
            if body:
                out.append(f"{kind}: {body}" if "\n" not in body else f"{kind}:\n{body}")
            else:
                out.append(f"{kind}:")
            continue

        out.append(line)
        i += 1

    return "\n".join(out)


def clean_markdown_for_embedding(raw_md: str) -> str:
    """Clean MkDocs Markdown for embedding while preserving fenced code blocks intact."""
    if not raw_md:
        return ""

    text = raw_md.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Strip YAML frontmatter at top of file if present.
    text = _FRONTMATTER_RE.sub("", text)

    # 2. Protect fenced code blocks BEFORE any cleaning regexes.
    fenced_blocks: list[str] = []

    def _stash_fence(match: re.Match[str]) -> str:
        leading_nl = match.group(1)
        full_block = match.group(0)[len(leading_nl) :]
        token = f"__FENCED_CODE_BLOCK_{len(fenced_blocks)}__"
        fenced_blocks.append(full_block)
        return f"{leading_nl}{token}"

    text = _FENCED_CODE_RE.sub(_stash_fence, text)

    # 3. Protect inline code spans so tags like `<h2>` inside backticks stay intact.
    inline_codes: list[str] = []

    def _stash_inline(match: re.Match[str]) -> str:
        token = f"__INLINE_CODE_SPAN_{len(inline_codes)}__"
        inline_codes.append(match.group(0))
        return token

    text = _INLINE_CODE_RE.sub(_stash_inline, text)

    # 4. Strip HTML comments.
    text = _HTML_COMMENT_RE.sub("", text)

    # 5. Normalize MkDocs admonitions (!!! / ??? and > NOTE: blockquotes).
    text = _normalize_admonitions(text)

    # 6. Preserve alt text from HTML <img> tags, then strip autolinks & raw HTML tags.
    text = _HTML_IMG_ALT_RE.sub(lambda m: f"[Image: {m.group(1).strip()}]", text)
    text = _AUTOLINK_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)

    # 7. Convert Markdown images ![alt](path) -> [Image: alt].
    def _replace_md_image(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        return f"[Image: {alt}]" if alt else ""

    text = _MD_IMAGE_RE.sub(_replace_md_image, text)

    # 8. Unwrap Markdown inline & reference-style links; remove reference definitions.
    text = _MD_INLINE_LINK_RE.sub(r"\1", text)
    text = _MD_REF_LINK_RE.sub(r"\1", text)
    text = _MD_REF_DEF_RE.sub("", text)

    # 9. Remove Markdown attribute lists {: #id .class }.
    text = _ATTR_LIST_RE.sub("", text)

    # 10. Clean up trailing spaces, collapse accidental mid-line double spaces
    #     left by inline URL/tag removal (preserving leading indentation), and
    #     collapse excessive blank lines.
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped_right = line.rstrip()
        m_indent = re.match(r"^([ \t]*)(.*)$", stripped_right)
        if m_indent:
            indent, body = m_indent.group(1), m_indent.group(2)
            body = re.sub(r" {2,}", " ", body)
            cleaned_lines.append(f"{indent}{body}")
        else:
            cleaned_lines.append(stripped_right)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # 11. Restore inline code spans and fenced code blocks untouched.
    for idx, code in enumerate(inline_codes):
        text = text.replace(f"__INLINE_CODE_SPAN_{idx}__", code)
    for idx, block in enumerate(fenced_blocks):
        text = text.replace(f"__FENCED_CODE_BLOCK_{idx}__", block)

    return text.strip()
