"""Full LangGraph Agent Harness with SqliteSaver, InMemoryStore, and split-model routing.

Implements the Lab Section 10 architecture:
  START -> remember (fast helper) -> agent (main model + tools)
        --[tool_calls]--> tools (ToolNode) -> agent
        --[len(messages) > 8]--> summarize (fast helper + RemoveMessage) -> END
        --[otherwise]--> END
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from PIL import Image

from src.config import (
    AGENT_GRAPH_PATH,
    STATE_DB_PATH,
    get_runtime_models,
    load_gemini_api_key,
)
from src.tools import TOOLS

SYSTEM_PROMPT = """You are the MkDocs Guide Agent — an expert, grounded technical assistant for the MkDocs static site generator and timezone-aware date/time queries.

STRICT TOOL ROUTING RULES:
1. ALWAYS call `search_mkdocs_docs` for ANY question about MkDocs syntax, `mkdocs.yml` configuration (such as `nav`, `copyright`, `theme`, `plugins`, `site_name`), navigation, themes, template overrides (`custom_dir`), CLI commands, installation, deployment, writing Markdown pages, or documentation screenshots. NEVER answer MkDocs documentation facts from pretraining memory alone.
2. ALWAYS call `get_time` whenever the user asks for today's date, the current time, the current day/year, or anything requiring the current year (such as generating a `copyright` line for `mkdocs.yml`). If the user asks for the time where they live and their city/location is in your long-term memory (e.g., Cairo -> `Africa/Cairo`), pass the matching IANA timezone to `get_time`. Do NOT call `get_time` if the user is merely introducing themselves without asking for the date or time.
3. When a request requires BOTH MkDocs documentation syntax AND the current year/date (e.g., "`copyright` line for my mkdocs.yml with the current year"), you MUST call BOTH `search_mkdocs_docs` AND `get_time` before writing your final answer.
4. Do NOT call any tools for simple greetings, small talk, or general questions about what you can help with (e.g., "Hi, what can you help me with?").

GROUNDING & FORMATTING RULES:
- Cite the exact MkDocs source file(s) returned by `search_mkdocs_docs` (e.g., `user-guide/configuration.md`, `user-guide/writing-your-docs.md`, `user-guide/customizing-your-theme.md`).
- Preserve exact YAML indentation and CLI syntax from the retrieved documentation chunks.
- Whenever referencing or displaying a documentation screenshot, ALWAYS cite/use the verified local path (`assets/indexed_img/<filename>`) from `[Relevant Documentation Images]` — NEVER emit broken relative Markdown paths like `../../img/...` or `../img/...` copied from raw documentation chunks, and NEVER invent or guess an `image_path` not present in the tool output.
- Be accurate, clear, and concise."""

REMEMBER_PROMPT = """Extract any lasting personal facts about the user from their latest message (such as their name, city/country/timezone where they live, role, preferences, or ongoing project).
- If there is at least one lasting personal fact, output a single concise factual sentence (e.g., "User lives in Cairo and is building an MkDocs documentation site.").
- If the message is just a technical question, greeting, or contains NO personal facts about the user, reply with the exact single word: NONE"""

SUMMARIZE_PROMPT = """Update the rolling conversation summary to capture key technical questions, MkDocs configuration decisions, and tool findings from the conversation below. Keep it concise (3-5 bullet points max)."""


class AgentState(MessagesState):
    summary: str


def extract_text_content(content: Any) -> str:
    """Safely extract plain text from LangChain/Gemini string or multimodal block lists."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "".join(parts).strip()
    return str(content).strip()


def parse_retrieved_images(tool_output: str) -> list[dict[str, Any]]:
    """Parse `[Relevant Documentation Images]` lines emitted by `search_mkdocs_docs`."""
    images: list[dict[str, Any]] = []
    pattern = re.compile(
        r'^- Image \d+: source=([^\|]+)\s*\|\s*image_path=([^\|]+)\s*\|\s*'
        r'alt_text="([^"]*)"\s*\|\s*referenced_in=([^\|]+)\s*\|\s*cosine=([0-9.\-]+)',
        re.MULTILINE,
    )
    for m in pattern.finditer(tool_output or ""):
        images.append(
            {
                "source": m.group(1).strip(),
                "image_path": m.group(2).strip(),
                "alt_text": m.group(3).strip(),
                "referenced_in": m.group(4).strip(),
                "similarity": float(m.group(5).strip()),
            }
        )
    return images


def _is_non_fact_response(text: str) -> bool:
    """Return True if the helper model indicated no lasting personal facts were present."""
    cleaned = text.strip().strip("\"'`*_-").strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    normalized = re.sub(r"[\s\.,;:!\?]+$", "", lower).strip()
    if normalized in {"none", "n/a", "na", "null", "nil", "nothing", "no", "no facts"}:
        return True
    if re.match(r"^none\b", lower):
        return True
    non_fact_phrases = (
        "no personal fact",
        "no lasting personal fact",
        "no lasting fact",
        "no user fact",
        "no new personal fact",
        "no new fact",
        "no relevant personal fact",
        "no relevant fact",
        "no facts",
        "does not contain",
        "doesn't contain",
        "do not contain",
        "don't contain",
        "there are no personal",
        "there is no personal",
        "no information about the user",
        "nothing to remember",
    )
    return any(phrase in lower for phrase in non_fact_phrases)


def _sanitize_messages_for_gemini(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Sanitize conversation history so Gemini turn/function-call ordering is always valid.

    Enforces:
      - Conversation starts with a HumanMessage (drops leading AIMessage / ToolMessage).
      - Drops empty AIMessages that have neither text content nor tool_calls.
      - Drops dangling AIMessage(tool_calls) not immediately followed by matching ToolMessage(s).
      - Drops orphaned ToolMessages not immediately preceded by a matching AIMessage(tool_calls).
      - Ensures AIMessage(tool_calls) only follows HumanMessage or ToolMessage (never plain AIMessage).
      - Merges consecutive HumanMessages (e.g., after a prior failed turn) and consecutive plain AIMessages.
    """
    out: list[BaseMessage] = []
    i = 0
    n = len(messages)

    while i < n:
        msg = messages[i]

        # Skip embedded SystemMessages (agent_node prepends the authoritative SystemMessage)
        if isinstance(msg, SystemMessage):
            i += 1
            continue

        # HumanMessage: merge consecutive unanswered HumanMessages
        if isinstance(msg, HumanMessage):
            curr_txt = extract_text_content(msg.content)
            if out and isinstance(out[-1], HumanMessage):
                prev_txt = extract_text_content(out[-1].content)
                if prev_txt and curr_txt:
                    merged = f"{prev_txt}\n\n{curr_txt}"
                else:
                    merged = curr_txt or prev_txt
                out[-1] = HumanMessage(content=merged)
            else:
                out.append(msg)
            i += 1
            continue

        # Orphaned ToolMessage outside a valid AIMessage(tool_calls) group
        if isinstance(msg, ToolMessage):
            i += 1
            continue

        # AIMessage (either tool_calls or plain text)
        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                j = i + 1
                contiguous_tools: list[ToolMessage] = []
                while j < n and isinstance(messages[j], ToolMessage):
                    contiguous_tools.append(messages[j])
                    j += 1

                valid_prev = bool(out) and isinstance(out[-1], (HumanMessage, ToolMessage))

                expected_ids = [str(tc.get("id", "")) for tc in tool_calls]
                has_all_ids = all(bool(tid) for tid in expected_ids)

                matched_tools: list[ToolMessage] = []
                if valid_prev and contiguous_tools:
                    if has_all_ids:
                        expected_set = set(expected_ids)
                        seen_ids: set[str] = set()
                        for tm in contiguous_tools:
                            tm_id = str(getattr(tm, "tool_call_id", "") or "")
                            if tm_id in expected_set and tm_id not in seen_ids:
                                matched_tools.append(tm)
                                seen_ids.add(tm_id)
                        pair_complete = seen_ids == expected_set
                    else:
                        matched_tools = contiguous_tools[: len(tool_calls)]
                        pair_complete = len(matched_tools) >= len(tool_calls)
                else:
                    pair_complete = False

                if valid_prev and pair_complete:
                    out.append(msg)
                    out.extend(matched_tools)
                i = j
                continue

            # Plain AIMessage (no tool_calls)
            txt = extract_text_content(msg.content)
            if not txt:
                i += 1
                continue
            if not out:
                i += 1
                continue
            if isinstance(out[-1], AIMessage) and not (getattr(out[-1], "tool_calls", None) or []):
                prev_txt = extract_text_content(out[-1].content)
                merged = f"{prev_txt}\n\n{txt}" if prev_txt else txt
                out[-1] = AIMessage(content=merged)
            else:
                out.append(msg)
            i += 1
            continue

        if out:
            out.append(msg)
        i += 1

    while out and not isinstance(out[0], HumanMessage):
        out.pop(0)

    return out


def _invoke_with_rate_limit_retry(
    llm: Any,
    messages: list[BaseMessage],
    fallback_llms: list[Any] | None = None,
    max_attempts: int = 4,
) -> Any:
    """Invoke a Gemini chat model with RPM retry-delay AND RPD daily-quota failover."""
    import time

    candidates = [llm, *(fallback_llms or [])]
    last_exc: Exception | None = None

    for candidate in candidates:
        for attempt in range(max_attempts):
            try:
                return candidate.invoke(messages)
            except Exception as exc:
                last_exc = exc
                err = str(exc)
                upper = err.upper()
                is_daily_quota = (
                    "PERDAY" in upper
                    or "PER_DAY" in upper
                    or "DAILY" in upper
                    or "NOT_FOUND" in upper
                    or "404" in upper
                )
                if is_daily_quota:
                    break  # Immediately fail over to the next candidate model

                is_transient = any(
                    tok in upper
                    for tok in (
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "RATE_LIMIT",
                        "503",
                        "UNAVAILABLE",
                        "504",
                        "DEADLINE",
                        "TIMEOUT",
                    )
                )
                if not is_transient:
                    raise

                # On 503/504 high-demand stalls, fail over quickly after 1 retry
                if any(tok in upper for tok in ("503", "UNAVAILABLE", "504", "DEADLINE", "TIMEOUT")):
                    if attempt >= 1:
                        break
                    time.sleep(2.0)
                    continue

                # Parse Google's exact retryDelay hint when present
                m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", err, re.IGNORECASE)
                if not m:
                    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([0-9]+)s", err, re.IGNORECASE)
                raw_delay = float(m.group(1)) if m else 15.0 * (attempt + 1)
                if raw_delay > 120.0:
                    break  # Daily/long quota window -> switch to fallback model
                if attempt == max_attempts - 1:
                    break
                time.sleep(min(raw_delay + 2.0, 65.0))

    assert last_exc is not None
    raise last_exc


def build_agent(
    db_path: Path | str = STATE_DB_PATH,
    store: BaseStore | None = None,
) -> tuple[Any, InMemoryStore, sqlite3.Connection]:
    """Compile and return `(graph, store, sqlite_conn)`."""
    load_gemini_api_key()
    models = get_runtime_models()
    main_model_name = models["main_chat_model"]
    helper_model_name = models["helper_chat_model"]

    main_llm = ChatGoogleGenerativeAI(
        model=main_model_name,
        max_retries=1,
        timeout=30,
    ).bind_tools(TOOLS)

    main_fallback_names = [
        m
        for m in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash")
        if m != main_model_name
    ]
    main_fallbacks = [
        ChatGoogleGenerativeAI(model=m, max_retries=1, timeout=30).bind_tools(TOOLS)
        for m in main_fallback_names
    ]

    helper_llm = ChatGoogleGenerativeAI(
        model=helper_model_name,
        max_retries=1,
        timeout=30,
    )
    helper_fallbacks = [
        ChatGoogleGenerativeAI(model=m, max_retries=1, timeout=30)
        for m in ("gemini-3.5-flash-lite", "gemini-3.5-flash")
        if m != helper_model_name
    ]

    def remember_node(
        state: AgentState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> dict[str, Any]:
        user_id = config.get("configurable", {}).get("user_id", "default")
        # Find latest HumanMessage
        last_human = None
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                last_human = msg
                break
        if last_human is None:
            return {}

        user_text = extract_text_content(last_human.content)
        if not user_text:
            return {}

        try:
            resp = _invoke_with_rate_limit_retry(
                helper_llm,
                [
                    SystemMessage(content=REMEMBER_PROMPT),
                    HumanMessage(content=user_text),
                ],
                fallback_llms=helper_fallbacks,
            )
            fact = extract_text_content(resp.content)
        except Exception:
            return {}

        if fact and not _is_non_fact_response(fact):
            namespace = ("memories", user_id)
            existing = [
                str(item.value.get("fact", "")).strip().lower()
                for item in store.search(namespace)
            ]
            if fact.strip().lower() not in existing:
                store.put(namespace, str(uuid.uuid4()), {"fact": fact.strip()})
        return {}

    def agent_node(
        state: AgentState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ) -> dict[str, Any]:
        user_id = config.get("configurable", {}).get("user_id", "default")
        namespace = ("memories", user_id)
        memories = [
            str(item.value.get("fact", ""))
            for item in store.search(namespace)
            if item.value.get("fact")
        ]

        sys_parts = [SYSTEM_PROMPT]
        if memories:
            mem_block = "\n".join(f"- {m}" for m in memories)
            sys_parts.append(
                f"Known long-term facts about this user (from previous turns/threads):\n{mem_block}"
            )
        summary = (state.get("summary") or "").strip()
        if summary:
            sys_parts.append(f"Rolling summary of earlier conversation:\n{summary}")

        sanitized_history = _sanitize_messages_for_gemini(list(state["messages"]))
        prompt_messages: list[BaseMessage] = [
            SystemMessage(content="\n\n".join(sys_parts)),
            *sanitized_history,
        ]
        response = _invoke_with_rate_limit_retry(
            main_llm, prompt_messages, fallback_llms=main_fallbacks
        )
        return {"messages": [response]}

    def summarize_node(state: AgentState) -> dict[str, Any]:
        prev_summary = (state.get("summary") or "").strip()
        msgs = state["messages"]

        # Strict HumanMessage-boundary cut (Lab Section 7):
        # Always keep the entire latest turn starting at the latest HumanMessage intact
        # so remaining state ALWAYS starts with a HumanMessage and never splits a tool cycle.
        last_human_idx = -1
        for idx in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[idx], HumanMessage):
                last_human_idx = idx
                break

        if last_human_idx <= 0:
            return {}

        to_summarize = msgs[:last_human_idx]

        lines: list[str] = []
        if prev_summary:
            lines.append(f"Existing summary:\n{prev_summary}\n")
        lines.append("New turns to incorporate:")
        for m in to_summarize:
            role = m.__class__.__name__
            txt = extract_text_content(m.content)
            if txt:
                lines.append(f"{role}: {txt[:400]}")

        try:
            resp = _invoke_with_rate_limit_retry(
                helper_llm,
                [
                    SystemMessage(content=SUMMARIZE_PROMPT),
                    HumanMessage(content="\n".join(lines)),
                ],
                fallback_llms=helper_fallbacks,
            )
            new_summary = extract_text_content(resp.content) or prev_summary
        except Exception:
            new_summary = prev_summary

        removals = [
            RemoveMessage(id=m.id) for m in to_summarize if getattr(m, "id", None)
        ]
        return {"summary": new_summary, "messages": removals}

    def route(state: AgentState) -> Literal["tools", "summarize", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        if len(state["messages"]) > 8:
            return "summarize"
        return END

    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    builder = StateGraph(AgentState)
    builder.add_node("remember", remember_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "remember")
    builder.add_edge("remember", "agent")
    builder.add_conditional_edges(
        "agent",
        route,
        {"tools": "tools", "summarize": "summarize", END: END},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("summarize", END)

    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), check_same_thread=False, timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except Exception:
        pass
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()
    mem_store = store if isinstance(store, InMemoryStore) else InMemoryStore()

    graph = builder.compile(checkpointer=checkpointer, store=mem_store)
    return graph, mem_store, conn


def run_agent_turn(
    graph: Any,
    store: InMemoryStore,
    message: str,
    thread_id: str = "default",
    user_id: str = "default",
) -> dict[str, Any]:
    """Execute one user turn and return answer, tool trace, images, and memories."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

    # Stream node updates so every AIMessage and ToolMessage produced in this turn
    # is captured faithfully even if the `summarize` node prunes earlier messages.
    turn_msgs: list[BaseMessage] = []
    latest_summary = ""
    for update in graph.stream(
        {"messages": [HumanMessage(content=message)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, payload in update.items():
            if not isinstance(payload, dict):
                continue
            if "summary" in payload and payload["summary"]:
                latest_summary = str(payload["summary"])
            if node_name in ("agent", "tools"):
                for m in payload.get("messages", []):
                    if isinstance(m, BaseMessage):
                        turn_msgs.append(m)

    # Collect tool calls and pair them with their ToolMessage outputs
    tool_outputs_by_id: dict[str, str] = {}
    for m in turn_msgs:
        if isinstance(m, ToolMessage):
            tool_outputs_by_id[str(m.tool_call_id)] = extract_text_content(m.content)

    tool_calls_trace: list[dict[str, Any]] = []
    retrieved_images: list[dict[str, Any]] = []
    seen_img_paths: set[str] = set()

    for m in turn_msgs:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                tc_id = str(tc.get("id", ""))
                tc_name = str(tc.get("name", ""))
                tc_args = tc.get("args", {}) or {}
                output = tool_outputs_by_id.get(tc_id, "")
                tool_calls_trace.append(
                    {
                        "id": tc_id,
                        "name": tc_name,
                        "args": tc_args,
                        "output": output,
                    }
                )
                if tc_name == "search_mkdocs_docs":
                    for img in parse_retrieved_images(output):
                        if img["image_path"] not in seen_img_paths:
                            seen_img_paths.add(img["image_path"])
                            retrieved_images.append(img)

    # Final assistant answer is the last AIMessage without pending tool_calls
    final_answer = ""
    for m in reversed(turn_msgs):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            final_answer = extract_text_content(m.content)
            if final_answer:
                break

    if not latest_summary:
        snap = graph.get_state(config)
        if snap and snap.values:
            latest_summary = str(snap.values.get("summary", ""))

    memories = [
        str(item.value.get("fact", ""))
        for item in store.search(("memories", user_id))
        if item.value.get("fact")
    ]

    return {
        "thread_id": thread_id,
        "user_id": user_id,
        "message": message,
        "answer": final_answer,
        "tool_calls": tool_calls_trace,
        "retrieved_images": retrieved_images,
        "memories": memories,
        "summary": latest_summary,
    }


def get_thread_trace(graph: Any, thread_id: str) -> dict[str, Any]:
    """Read persisted SQLite checkpoint state for `thread_id`."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values:
        return {"thread_id": thread_id, "summary": "", "messages": []}

    serialized: list[dict[str, Any]] = []
    for m in snapshot.values.get("messages", []):
        entry: dict[str, Any] = {
            "type": m.__class__.__name__,
            "content": extract_text_content(m.content),
        }
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            entry["tool_calls"] = [
                {"name": tc.get("name"), "args": tc.get("args")}
                for tc in m.tool_calls
            ]
        if isinstance(m, ToolMessage):
            entry["tool_name"] = getattr(m, "name", "")
            entry["tool_call_id"] = getattr(m, "tool_call_id", "")
        serialized.append(entry)

    return {
        "thread_id": thread_id,
        "summary": snapshot.values.get("summary", ""),
        "messages": serialized,
    }


def _draw_fallback_graph_png(output_path: Path, models: dict[str, Any]) -> None:
    """Crisp matplotlib architecture fallback if mermaid.ink is unreachable."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(
        5.0,
        7.25,
        "MkDocs Guide Agent — LangGraph State Machine",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#1a202c",
    )

    nodes = {
        "START": (5.0, 6.45, 1.8, 0.55, "#edf2f7", "#4a5568", "__start__"),
        "remember": (
            5.0,
            5.35,
            3.8,
            0.72,
            "#ebf8ff",
            "#2b6cb0",
            f"remember\n({models['helper_chat_model']} -> InMemoryStore)",
        ),
        "agent": (
            5.0,
            3.95,
            3.8,
            0.82,
            "#e9d8fd",
            "#553c9a",
            f"agent\n({models['main_chat_model']} + Tools)",
        ),
        "tools": (
            8.1,
            2.35,
            3.1,
            0.82,
            "#fefcbf",
            "#975a16",
            "tools (ToolNode)\nsearch_mkdocs_docs | get_time",
        ),
        "summarize": (
            2.0,
            2.35,
            3.3,
            0.82,
            "#c6f6d5",
            "#276749",
            f"summarize\n({models['helper_chat_model']} + RemoveMessage)",
        ),
        "END": (5.0, 0.85, 1.8, 0.55, "#fed7d7", "#9b2c2c", "__end__"),
    }

    for _, (cx, cy, w, h, fc, ec, label) in nodes.items():
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.0,
        )
        ax.add_patch(box)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1a202c")

    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8, color="#2d3748")
    dashed_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.6, ls="--", color="#4a5568")

    # START -> remember -> agent
    ax.annotate("", xy=(5.0, 5.75), xytext=(5.0, 6.14), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 4.40), xytext=(5.0, 4.95), arrowprops=arrow_kw)

    # agent -> tools (tool_calls) and tools -> agent
    ax.annotate("", xy=(7.6, 2.80), xytext=(6.4, 3.55), arrowprops=dashed_kw)
    ax.text(7.55, 3.35, "tool_calls", fontsize=8.5, color="#975a16", fontweight="bold")
    ax.annotate(
        "",
        xy=(6.95, 3.95),
        xytext=(8.6, 2.80),
        arrowprops=dict(**arrow_kw, connectionstyle="arc3,rad=0.25"),
    )

    # agent -> summarize (>8 msgs) -> END
    ax.annotate("", xy=(2.4, 2.80), xytext=(3.8, 3.55), arrowprops=dashed_kw)
    ax.text(2.05, 3.35, "len(msgs) > 8", fontsize=8.5, color="#276749", fontweight="bold")
    ax.annotate("", xy=(4.3, 1.15), xytext=(2.4, 1.90), arrowprops=arrow_kw)

    # agent -> END (done)
    ax.annotate("", xy=(5.0, 1.18), xytext=(5.0, 3.50), arrowprops=dashed_kw)
    ax.text(5.15, 2.35, "direct answer", fontsize=8.5, color="#4a5568")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_agent_graph(
    graph: Any,
    output_path: Path | str = AGENT_GRAPH_PATH,
) -> Path:
    """Export compiled LangGraph diagram to PNG and assert PIL opens it cleanly."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rendered = False
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        if png_bytes and len(png_bytes) > 500:
            out.write_bytes(png_bytes)
            rendered = True
    except Exception:
        rendered = False

    if not rendered:
        _draw_fallback_graph_png(out, get_runtime_models())

    # Assert PNG opens cleanly with Pillow
    with Image.open(out) as im:
        im.verify()
    return out
