"""Persistent ChromaDB multimodal vector store with explicit cosine geometry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from src.config import CHROMA_DIR, COLLECTION_NAME
from src.embeddings import GeminiMultimodalEmbedder


class MkDocsVectorDB:
    """Persistent ChromaDB wrapper enforcing ``hnsw:space='cosine'``."""

    def __init__(
        self,
        persist_dir: Path | str = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self) -> None:
        """Delete and recreate the collection cleanly with cosine distance."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def distance_space(self) -> str:
        meta = self.collection.metadata or {}
        return str(meta.get("hnsw:space", "l2"))

    def upsert_items(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def count_by_modality(self) -> dict[str, int]:
        total = self.collection.count()
        text_res = self.collection.get(where={"modality": "text"}, include=[])
        img_res = self.collection.get(where={"modality": "image"}, include=[])
        return {
            "total": total,
            "text": len(text_res.get("ids", [])),
            "image": len(img_res.get("ids", [])),
        }

    def query_text(
        self,
        query_vec: list[float],
        k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k text chunks using cosine similarity (1 - distance)."""
        counts = self.count_by_modality()
        if counts["text"] == 0:
            return []
        n_results = min(k, counts["text"])
        res = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where={"modality": "text"},
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = 1.0 - float(dist)
            hits.append(
                {
                    "id": cid,
                    "similarity": round(sim, 4),
                    "distance": round(float(dist), 4),
                    "cleaned_text": doc,
                    "raw_markdown": meta.get("raw_markdown", doc),
                    "source": meta.get("source", ""),
                    "title": meta.get("title", ""),
                    "section": meta.get("section", ""),
                    "breadcrumb": meta.get("breadcrumb", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    "char_len": meta.get("char_len", len(doc)),
                }
            )
        return hits

    def query_images(
        self,
        query_vec: list[float],
        k: int = 2,
        min_sim: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k cross-modal image hits above ``min_sim`` cosine threshold."""
        counts = self.count_by_modality()
        if counts["image"] == 0:
            return []
        n_results = min(k, counts["image"])
        res = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where={"modality": "image"},
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = 1.0 - float(dist)
            if sim < min_sim:
                continue
            hits.append(
                {
                    "id": cid,
                    "similarity": round(sim, 4),
                    "distance": round(float(dist), 4),
                    "document": doc,
                    "source": meta.get("source", ""),
                    "image_path": meta.get("image_path", ""),
                    "alt_text": meta.get("alt_text", ""),
                    "referenced_in": meta.get("referenced_in", ""),
                    "width": meta.get("width", 0),
                    "height": meta.get("height", 0),
                }
            )
        return hits

    def verify_distance_geometry(
        self,
        query_text: str,
        embedder: GeminiMultimodalEmbedder | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Lab Section 13 empirical verification of L2 norms & distance equivalence.

        Confirms for unit-normalized vectors:
          - ``||v||_2 ≈ 1.0000``
          - ``dot(q, v) ≈ cos(q, v)``
          - ``L2(q, v)^2 ≈ 2 - 2 * cos(q, v)``
          - Cosine, Dot, and L2 rankings match while L1 can diverge.
        """
        emb = embedder or GeminiMultimodalEmbedder()
        q = np.array(emb.embed_text(query_text), dtype=np.float64)
        q_norm = float(np.linalg.norm(q))

        all_items = self.collection.get(
            where={"modality": "text"},
            include=["embeddings", "metadatas"],
        )
        ids = all_items["ids"]
        metas = all_items["metadatas"]
        vecs = np.array(all_items["embeddings"], dtype=np.float64)

        norms = np.linalg.norm(vecs, axis=1)
        norm_stats = {
            "count": int(len(norms)),
            "min": round(float(np.min(norms)), 6),
            "mean": round(float(np.mean(norms)), 6),
            "max": round(float(np.max(norms)), 6),
            "query_norm": round(q_norm, 6),
        }

        dots = vecs @ q
        cosines = dots / (norms * q_norm + 1e-12)
        l2_dists = np.linalg.norm(vecs - q, axis=1)
        l1_dists = np.sum(np.abs(vecs - q), axis=1)

        rank_cos = np.argsort(-cosines)[:top_k]
        rank_dot = np.argsort(-dots)[:top_k]
        rank_l2 = np.argsort(l2_dists)[:top_k]
        rank_l1 = np.argsort(l1_dists)[:top_k]

        rows: list[dict[str, Any]] = []
        for rank_idx, idx in enumerate(rank_cos, start=1):
            cos_val = float(cosines[idx])
            dot_val = float(dots[idx])
            l2_val = float(l2_dists[idx])
            l1_val = float(l1_dists[idx])
            l2_sq = l2_val * l2_val
            expected_l2_sq = 2.0 - 2.0 * cos_val
            rows.append(
                {
                    "rank": rank_idx,
                    "id": ids[idx],
                    "source": metas[idx].get("source", ""),
                    "breadcrumb": metas[idx].get("breadcrumb", ""),
                    "cosine": round(cos_val, 6),
                    "dot": round(dot_val, 6),
                    "l2": round(l2_val, 6),
                    "l2_sq": round(l2_sq, 6),
                    "two_minus_2cos": round(expected_l2_sq, 6),
                    "identity_error": round(abs(l2_sq - expected_l2_sq), 6),
                    "l1": round(l1_val, 6),
                }
            )

        return {
            "query": query_text,
            "collection_space": self.distance_space(),
            "l2_norm_stats": norm_stats,
            "top_k_cosine_ids": [ids[i] for i in rank_cos],
            "top_k_dot_ids": [ids[i] for i in rank_dot],
            "top_k_l2_ids": [ids[i] for i in rank_l2],
            "top_k_l1_ids": [ids[i] for i in rank_l1],
            "cos_dot_rank_identical": [ids[i] for i in rank_cos] == [ids[i] for i in rank_dot],
            "cos_l2_rank_identical": [ids[i] for i in rank_cos] == [ids[i] for i in rank_l2],
            "cos_l1_rank_identical": [ids[i] for i in rank_cos] == [ids[i] for i in rank_l1],
            "max_dot_cos_diff": round(float(np.max(np.abs(dots - cosines))), 6),
            "max_l2sq_identity_err": round(
                float(np.max(np.abs((l2_dists**2) - (2.0 - 2.0 * cosines)))), 6
            ),
            "comparison_table": rows,
        }
