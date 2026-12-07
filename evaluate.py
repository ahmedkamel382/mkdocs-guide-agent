"""Automated 7-Query Evaluation & Artifact Capture Suite (Deliverables 5 & 7).

Executes all 4 verbatim mandatory routing questions + 3 rich verification
queries, verifies strict quality gates, and writes:
  - outputs/d5_retrieval_contexts.md  (raw ChromaDB text + image retrieval)
  - outputs/d7_agent_traces.md        (live LangGraph tool traces & answers)
  - outputs/evaluation_summary.json   (structured gate results)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from src.agent import build_agent, export_agent_graph, run_agent_turn
from src.config import OUTPUTS_DIR, STATE_DB_PATH, get_runtime_models
from src.tools import IMAGE_MIN_SIM, retrieve_mkdocs_context

D5_PATH = OUTPUTS_DIR / "d5_retrieval_contexts.md"
D7_PATH = OUTPUTS_DIR / "d7_agent_traces.md"
EVAL_JSON_PATH = OUTPUTS_DIR / "evaluation_summary.json"


QUERIES: list[dict[str, Any]] = [
    {
        "id": "Q1",
        "tag": "Docs only — Verbatim Mandatory",
        "prompt": "How do I add a page to the navigation?",
        "thread_id": "eval-q1",
        "user_id": "eval-user",
        "do_retrieval_d5": True,
    },
    {
        "id": "Q2",
        "tag": "Docs only — Theming & Customization",
        "prompt": "How do I customize a built-in theme or override template blocks in MkDocs?",
        "thread_id": "eval-q2",
        "user_id": "eval-user",
        "do_retrieval_d5": True,
    },
    {
        "id": "Q3",
        "tag": "Time only — Verbatim Mandatory",
        "prompt": "What's today's date?",
        "thread_id": "eval-q3",
        "user_id": "eval-user",
        "do_retrieval_d5": True,
    },
    {
        "id": "Q4",
        "tag": "Both tools — Verbatim Mandatory",
        "prompt": "Give me the `copyright` line for my mkdocs.yml with the current year.",
        "thread_id": "eval-q4",
        "user_id": "eval-user",
        "do_retrieval_d5": True,
    },
    {
        "id": "Q5",
        "tag": "No tool — Verbatim Mandatory",
        "prompt": "Hi, what can you help me with?",
        "thread_id": "eval-q5",
        "user_id": "eval-user",
        "do_retrieval_d5": True,
    },
    {
        "id": "Q6",
        "tag": "Bonus 1 — Multimodal Image Search",
        "prompt": "What does the default MkDocs initial site layout look like? Show me any relevant screenshot from the docs.",
        "thread_id": "eval-q6",
        "user_id": "eval-user",
        "do_retrieval_d5": True,
    },
    {
        "id": "Q7",
        "tag": "Cross-Thread Long-Term Memory + Tool Chaining",
        "turns": [
            {
                "prompt": "Hi, I live in Cairo and I'm building an MkDocs documentation site.",
                "thread_id": "mem-1",
                "user_id": "ahmed",
            },
            {
                "prompt": "What time is it where I live?",
                "thread_id": "mem-2",
                "user_id": "ahmed",
            },
        ],
        "do_retrieval_d5": False,
    },
]


def _evaluate_gate(qid: str, trace: dict[str, Any], extra: dict[str, Any] | None = None) -> tuple[bool, str]:
    tools = [tc["name"] for tc in trace.get("tool_calls", [])]
    answer = trace.get("answer", "")
    ans_lower = answer.lower()
    now_utc = datetime.now(ZoneInfo("UTC"))
    year_str = str(now_utc.year)

    if qid == "Q1":
        ok_tools = ("search_mkdocs_docs" in tools) and ("get_time" not in tools)
        ok_yaml = "nav:" in ans_lower or "nav" in ans_lower
        ok_cite = ("writing-your-docs.md" in ans_lower) or ("configuration.md" in ans_lower)
        passed = ok_tools and ok_yaml and ok_cite
        reason = f"tools={tools}, has_nav={ok_yaml}, has_citation={ok_cite}"
        return passed, reason

    if qid == "Q2":
        ok_tools = ("search_mkdocs_docs" in tools) and ("get_time" not in tools)
        ok_dir = "custom_dir" in ans_lower
        ok_cite = "customizing-your-theme.md" in ans_lower
        passed = ok_tools and ok_dir and ok_cite
        reason = f"tools={tools}, has_custom_dir={ok_dir}, has_citation={ok_cite}"
        return passed, reason

    if qid == "Q3":
        ok_tools = ("get_time" in tools) and ("search_mkdocs_docs" not in tools)
        ok_date = (year_str in answer) and (
            now_utc.strftime("%B").lower() in ans_lower
            or now_utc.strftime("%Y-%m-%d") in answer
        )
        passed = ok_tools and ok_date
        reason = f"tools={tools}, has_current_date={ok_date}"
        return passed, reason

    if qid == "Q4":
        ok_both = ("search_mkdocs_docs" in tools) and ("get_time" in tools)
        ok_copy = "copyright:" in ans_lower
        ok_year = year_str in answer
        passed = ok_both and ok_copy and ok_year
        reason = f"tools={tools}, has_copyright_yaml={ok_copy}, has_year_{year_str}={ok_year}"
        return passed, reason

    if qid == "Q5":
        ok_zero = len(tools) == 0
        ok_helpful = len(answer.strip()) >= 30 and ("mkdocs" in ans_lower)
        passed = ok_zero and ok_helpful
        reason = f"tools={tools}, answer_len={len(answer)}"
        return passed, reason

    if qid == "Q6":
        ok_search = "search_mkdocs_docs" in tools
        imgs = trace.get("retrieved_images", [])
        ok_img = len(imgs) >= 1 and any("assets/indexed_img/" in i.get("image_path", "") for i in imgs)
        ok_mention = any(
            Path(i["image_path"]).name.lower() in ans_lower or i["source"].lower() in ans_lower
            for i in imgs
        )
        passed = ok_search and ok_img and ok_mention
        reason = f"tools={tools}, matched_images={[i['image_path'] for i in imgs]}, mentioned_in_answer={ok_mention}"
        return passed, reason

    if qid == "Q7":
        turn1 = (extra or {}).get("turn1", {})
        memories_after_t1 = turn1.get("memories", [])
        saved_cairo = any("cairo" in m.lower() for m in memories_after_t1)
        t2_tools = trace.get("tool_calls", [])
        called_cairo_tz = any(
            tc["name"] == "get_time" and "cairo" in str(tc.get("args", {})).lower()
            for tc in t2_tools
        )
        passed = saved_cairo and called_cairo_tz
        reason = f"memories_t1={memories_after_t1}, t2_tool_calls={[(tc['name'], tc['args']) for tc in t2_tools]}"
        return passed, reason

    return False, "Unknown query ID"


def _write_d5_markdown(retrievals: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Deliverable 5 — Raw Vector DB Retrieval Contexts",
        "",
        f"Collection: `mkdocs_multimodal` | Metric: `hnsw:space=\"cosine\"` | Image threshold: `min_sim >= {IMAGE_MIN_SIM}`",
        "",
    ]
    for item in retrievals:
        lines.append(f"## {item['id']} ({item['tag']})")
        lines.append(f"**Query:** `{item['prompt']}`")
        lines.append("")
        lines.append("### Top-4 Retrieved Text Chunks")
        for idx, hit in enumerate(item["retrieval"]["text_hits"], start=1):
            snippet = hit["raw_markdown"].strip()
            if len(snippet) > 450:
                snippet = snippet[:450].rstrip() + "\n... [truncated for report readability]"
            lines.append(
                f"**{idx}. `{hit['source']}`** — `{hit['breadcrumb']}` "
                f"(cosine = `{hit['similarity']:.4f}`)"
            )
            lines.append("````markdown")
            lines.append(snippet)
            lines.append("````")
            lines.append("")

        img_hits = item["retrieval"]["image_hits"]
        lines.append("### Matched Cross-Modal Images (`docs/img/`)")
        if img_hits:
            for idx, img in enumerate(img_hits, start=1):
                lines.append(
                    f"- **{idx}. `{img['source']}`** (`{img['image_path']}`) — "
                    f"alt: \"{img['alt_text']}\" | referenced in: `{img['referenced_in']}` | "
                    f"cosine = `{img['similarity']:.4f}`"
                )
        else:
            lines.append(f"- *None above `min_sim = {IMAGE_MIN_SIM}`*")
        lines.append("")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    D5_PATH.write_text("\n".join(lines), encoding="utf-8")


def _write_d7_markdown(results: list[dict[str, Any]], models: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Deliverable 7 — Live LangGraph Agent Traces",
        "",
        f"Main model: `{models['main_chat_model']}` | Helper model: `{models['helper_chat_model']}` | Embedding model: `{models['embedding_model']}` ({models.get('embedding_dims', 768)}-d)",
        "",
    ]
    for res in results:
        status = "PASS" if res["passed"] else "FAIL"
        lines.append(f"## {res['id']} ({res['tag']}) — [{status}]")
        lines.append(f"- **Gate check:** `{res['gate_reason']}`")

        if res["id"] == "Q7":
            for t_idx, turn in enumerate(res["turns"], start=1):
                lines.append(
                    f"\n### Turn {t_idx} (`thread_id=\"{turn['thread_id']}\"`, `user_id=\"{turn['user_id']}\"`)"
                )
                lines.append(f"**User:** {turn['message']}")
                lines.append(f"**Memories after turn:** `{turn['memories']}`")
                tcs = turn.get("tool_calls", [])
                if tcs:
                    lines.append("**Tools Called:**")
                    for tc in tcs:
                        lines.append(f"- `{tc['name']}({json.dumps(tc['args'])})`")
                        out_preview = tc["output"][:350].replace("\n", " ")
                        lines.append(f"  - Output preview: `{out_preview}`")
                else:
                    lines.append("**Tools Called:** `None (0 tool calls)`")
                lines.append("\n**Final Answer:**")
                lines.append(turn["answer"])
                lines.append("")
        else:
            trace = res["trace"]
            lines.append(
                f"- **Thread / User:** `thread_id=\"{trace['thread_id']}\"`, `user_id=\"{trace['user_id']}\"`"
            )
            lines.append(f"\n**User:** {trace['message']}")
            tcs = trace.get("tool_calls", [])
            if tcs:
                lines.append("\n**Tools Called:**")
                for tc in tcs:
                    lines.append(f"- `{tc['name']}({json.dumps(tc['args'])})`")
                    out_preview = tc["output"][:380].replace("\n", " ")
                    lines.append(f"  - Output preview: `{out_preview}`")
            else:
                lines.append("\n**Tools Called:** `None (0 tool calls)`")

            if trace.get("retrieved_images"):
                lines.append("\n**Retrieved Documentation Images:**")
                for img in trace["retrieved_images"]:
                    lines.append(
                        f"- `{img['source']}` -> `{img['image_path']}` "
                        f"(alt=\"{img['alt_text']}\", cosine=`{img['similarity']:.4f}`)"
                    )

            lines.append("\n**Final Answer:**")
            lines.append(trace["answer"])
            lines.append("")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    D7_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(reset_state_db: bool = True) -> dict[str, Any]:
    if reset_state_db and STATE_DB_PATH.exists():
        try:
            STATE_DB_PATH.unlink()
        except Exception:
            pass

    models = get_runtime_models()
    graph, store, conn = build_agent(db_path=STATE_DB_PATH)
    try:
        graph_png = export_agent_graph(graph)
        print(f"[GRAPH] Exported {graph_png} ({graph_png.stat().st_size} bytes)")

        d5_records: list[dict[str, Any]] = []
        d7_records: list[dict[str, Any]] = []

        for q in QUERIES:
            qid = q["id"]
            tag = q["tag"]

            if q.get("do_retrieval_d5"):
                ret = retrieve_mkdocs_context(q["prompt"], k_text=4, k_images=2, min_image_sim=IMAGE_MIN_SIM)
                d5_records.append(
                    {
                        "id": qid,
                        "tag": tag,
                        "prompt": q["prompt"],
                        "retrieval": ret,
                    }
                )

            if qid == "Q7":
                t1_spec, t2_spec = q["turns"]
                print(f"[EVAL] Running {qid} Turn 1 ({t1_spec['thread_id']})...")
                t1_trace = run_agent_turn(
                    graph,
                    store,
                    t1_spec["prompt"],
                    thread_id=t1_spec["thread_id"],
                    user_id=t1_spec["user_id"],
                )
                time.sleep(1.0)
                print(f"[EVAL] Running {qid} Turn 2 ({t2_spec['thread_id']})...")
                t2_trace = run_agent_turn(
                    graph,
                    store,
                    t2_spec["prompt"],
                    thread_id=t2_spec["thread_id"],
                    user_id=t2_spec["user_id"],
                )
                passed, reason = _evaluate_gate(qid, t2_trace, extra={"turn1": t1_trace})
                d7_records.append(
                    {
                        "id": qid,
                        "tag": tag,
                        "passed": passed,
                        "gate_reason": reason,
                        "turns": [t1_trace, t2_trace],
                    }
                )
                print(f"       -> {qid} {'PASS' if passed else 'FAIL'} | {reason}")
            else:
                print(f"[EVAL] Running {qid} ({tag})...")
                trace = run_agent_turn(
                    graph,
                    store,
                    q["prompt"],
                    thread_id=q["thread_id"],
                    user_id=q["user_id"],
                )
                passed, reason = _evaluate_gate(qid, trace)
                d7_records.append(
                    {
                        "id": qid,
                        "tag": tag,
                        "passed": passed,
                        "gate_reason": reason,
                        "trace": trace,
                    }
                )
                print(f"       -> {qid} {'PASS' if passed else 'FAIL'} | {reason}")
                time.sleep(1.0)

        _write_d5_markdown(d5_records)
        _write_d7_markdown(d7_records, models)

        passed_count = sum(1 for r in d7_records if r["passed"])
        summary = {
            "models": {
                "main_chat_model": models["main_chat_model"],
                "helper_chat_model": models["helper_chat_model"],
                "embedding_model": models["embedding_model"],
                "embedding_dims": models.get("embedding_dims", 768),
            },
            "image_min_sim": IMAGE_MIN_SIM,
            "passed": passed_count,
            "total": len(d7_records),
            "all_passed": passed_count == len(d7_records),
            "d5_retrievals": d5_records,
            "d7_results": d7_records,
        }
        EVAL_JSON_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\n=== EVALUATION COMPLETE: {passed_count}/{len(d7_records)} GATES PASSED ===")
        print(f"Saved: {D5_PATH}, {D7_PATH}, {EVAL_JSON_PATH}")
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    result = run_evaluation(reset_state_db=True)
    sys.exit(0 if result["all_passed"] else 1)
