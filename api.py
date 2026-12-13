"""Bonus 2A — FastAPI Backend for the MkDocs Guide Agent.

Endpoints:
  - GET  /health            -> active models + ChromaDB text/image counts & metric
  - POST /chat              -> run LangGraph agent turn and return answer, tool trace, images, memories
  - GET  /trace/{thread_id} -> read persisted SQLite checkpoint trace for a thread
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import threading
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent import build_agent, get_thread_trace, run_agent_turn
from src.config import STATE_DB_PATH, get_runtime_models
from src.tools import get_vectordb

_RUNTIME: dict[str, Any] = {}
_RUNTIME_LOCK = threading.Lock()


def _ensure_agent() -> tuple[Any, Any]:
    with _RUNTIME_LOCK:
        if "graph" not in _RUNTIME:
            graph, store, conn = build_agent(db_path=STATE_DB_PATH)
            _RUNTIME["graph"] = graph
            _RUNTIME["store"] = store
            _RUNTIME["conn"] = conn
        return _RUNTIME["graph"], _RUNTIME["store"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    conn = _RUNTIME.pop("conn", None)
    _RUNTIME.pop("graph", None)
    _RUNTIME.pop("store", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


app = FastAPI(
    title="MkDocs Guide Agent API",
    description="Agentic Multimodal RAG (LangGraph + Persistent ChromaDB + Gemini API)",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User query or message")
    thread_id: str = Field(default="default", description="Conversation thread ID")
    user_id: str = Field(default="default", description="User ID for long-term memory")

    @field_validator("message")
    @classmethod
    def _validate_message(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("message must not be empty or whitespace-only")
        return stripped

    @field_validator("thread_id", "user_id")
    @classmethod
    def _normalize_ids(cls, v: str) -> str:
        stripped = (v or "").strip()
        return stripped or "default"


class ChatResponse(BaseModel):
    answer: str
    tool_calls: list[dict[str, Any]]
    retrieved_images: list[dict[str, Any]]
    memories: list[str]


@app.get("/health")
def health() -> dict[str, Any]:
    models = get_runtime_models()
    db = get_vectordb()
    counts = db.count_by_modality()
    return {
        "status": "ok",
        "models": {
            "main_chat_model": models["main_chat_model"],
            "helper_chat_model": models["helper_chat_model"],
            "embedding_model": models["embedding_model"],
            "embedding_dims": models.get("embedding_dims", 768),
        },
        "vectordb": {
            "collection": db.collection_name,
            "distance_metric": db.distance_space(),
            "text_chunks": counts["text"],
            "indexed_images": counts["image"],
            "total_items": counts["total"],
        },
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        graph, store = _ensure_agent()
        result = run_agent_turn(
            graph=graph,
            store=store,
            message=req.message,
            thread_id=req.thread_id,
            user_id=req.user_id,
        )
        return ChatResponse(
            answer=result["answer"],
            tool_calls=result["tool_calls"],
            retrieved_images=result["retrieved_images"],
            memories=result["memories"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/trace/{thread_id}")
def trace(thread_id: str) -> dict[str, Any]:
    try:
        graph, _ = _ensure_agent()
        return get_thread_trace(graph, thread_id=thread_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
