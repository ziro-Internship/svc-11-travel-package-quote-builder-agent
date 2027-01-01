"""Semantic document retrieval backed by FAISS + JSON metadata (Day 10).

Security & reliability:
- Reads only raw numeric FAISS vectors (`index.faiss`) and plain JSON chunk
  metadata (`chunks.json`, `metadata.json`) — zero pickle deserialization.
- Returns real cosine similarity scores computed by FAISS `IndexFlatIP` over
  L2-normalized vectors; never invents scores.
- Handles empty queries, missing indexes, insufficient similarity confidence,
  and retrieval exceptions gracefully without fabricating document content.
- Exposes `source_filename` only (never private absolute filesystem paths).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.rag.embeddings import EmbeddingProvider, get_embedding_provider
from app.rag.ingest import (
    DEFAULT_KNOWLEDGE_BASE_DIR,
    DEFAULT_VECTOR_STORE_DIR,
    ingest_documents,
)

DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.08
_AUTO_INGEST_LOCK = threading.Lock()


class TravelDocumentRetriever:
    """Safe FAISS-based retriever for synthetic travel agency policy documents."""

    def __init__(
        self,
        *,
        vector_store_dir: Path | str = DEFAULT_VECTOR_STORE_DIR,
        embedding_provider: EmbeddingProvider | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        auto_ingest: bool = False,
    ) -> None:
        self.vector_store_dir = Path(vector_store_dir)
        self._embedding_provider = embedding_provider
        self.top_k = max(1, int(top_k))
        self.min_score = float(min_score)
        self.auto_ingest = bool(auto_ingest)
        self._index: Any | None = None
        self._chunks: list[dict[str, Any]] | None = None
        self._meta: dict[str, Any] | None = None
        self._load_lock = threading.Lock()

    def _get_provider(self) -> EmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider()
        return self._embedding_provider

    def _load_index(self) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
        if self._index is not None and self._chunks is not None and self._meta is not None:
            return self._index, self._chunks, self._meta

        with self._load_lock:
            if self._index is not None and self._chunks is not None and self._meta is not None:
                return self._index, self._chunks, self._meta

            index_path = self.vector_store_dir / "index.faiss"
            chunks_path = self.vector_store_dir / "chunks.json"
            meta_path = self.vector_store_dir / "metadata.json"

            if not (index_path.is_file() and chunks_path.is_file() and meta_path.is_file()):
                if self.auto_ingest and DEFAULT_KNOWLEDGE_BASE_DIR.is_dir():
                    with _AUTO_INGEST_LOCK:
                        if not (index_path.is_file() and chunks_path.is_file() and meta_path.is_file()):
                            report = ingest_documents(
                                knowledge_base_dir=DEFAULT_KNOWLEDGE_BASE_DIR,
                                vector_store_dir=self.vector_store_dir,
                                embedding_provider=self._get_provider(),
                            )
                            if report.get("status") != "ok":
                                raise FileNotFoundError(
                                    "RAG vector index could not be built from knowledge_base."
                                )
                else:
                    raise FileNotFoundError("RAG vector index is missing or incomplete. Run document ingestion first.")

            # Inner product index loaded safely from raw numeric vectors (no pickle).
            index = faiss.read_index(str(index_path))
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            if not isinstance(chunks, list) or not isinstance(meta, dict):
                raise ValueError("RAG vector index metadata is corrupted or invalid.")
            if int(index.ntotal) != len(chunks):
                raise ValueError(
                    f"RAG vector index is out of sync (vectors={index.ntotal}, chunks={len(chunks)})."
                )

            self._index = index
            self._chunks = chunks
            self._meta = meta
            return index, chunks, meta

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Search the travel knowledge base and return structured results."""
        clean_query = (query or "").strip() if isinstance(query, str) else ""
        if not clean_query:
            return {
                "query": "",
                "retrieval_status": "invalid_query",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": None,
                "error": "Query must be a non-empty string.",
            }

        k = max(1, min(int(top_k if top_k is not None else self.top_k), 10))
        threshold = self.min_score if min_score is None else float(min_score)

        try:
            index, chunks, meta = self._load_index()
        except FileNotFoundError as exc:
            return {
                "query": clean_query,
                "retrieval_status": "index_missing",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": None,
                "error": str(exc),
            }
        except Exception as exc:
            return {
                "query": clean_query,
                "retrieval_status": "error",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": None,
                "error": f"Failed to load vector index: {exc}",
            }

        if not chunks or index.ntotal == 0:
            return {
                "query": clean_query,
                "retrieval_status": "no_relevant_information",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": meta.get("embedding_model"),
                "error": None,
            }

        try:
            provider = self._get_provider()
            q_vec = provider.embed_query(clean_query)
            q_arr = np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32)
            if q_arr.shape[1] != index.d:
                return {
                    "query": clean_query,
                    "retrieval_status": "error",
                    "results": [],
                    "source_filenames": [],
                    "sections": [],
                    "chunk_ids": [],
                    "context_text": "",
                    "embedding_model": provider.model_name,
                    "error": (
                        f"Embedding dimension mismatch: query has {q_arr.shape[1]}, "
                        f"index expects {index.d}."
                    ),
                }
            search_k = min(k, int(index.ntotal))
            scores, indices = index.search(q_arr, search_k)
        except Exception as exc:
            return {
                "query": clean_query,
                "retrieval_status": "error",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": meta.get("embedding_model"),
                "error": f"Retrieval failed: {exc}",
            }

        results: list[dict[str, Any]] = []
        source_filenames: list[str] = []
        sections: list[str] = []
        chunk_ids: list[str] = []

        for score_val, idx_val in zip(scores[0], indices[0]):
            if idx_val < 0 or idx_val >= len(chunks):
                continue
            score = round(float(score_val), 4)
            if score < threshold:
                continue
            chunk = chunks[int(idx_val)]
            src = str(chunk.get("source_filename", ""))
            sec = str(chunk.get("section", ""))
            cid = str(chunk.get("chunk_id", ""))
            results.append(
                {
                    "chunk_id": cid,
                    "document_id": chunk.get("document_id", ""),
                    "document_title": chunk.get("document_title", ""),
                    "document_version": chunk.get("document_version", ""),
                    "source_filename": src,
                    "section": sec,
                    "content": chunk.get("raw_content") or chunk.get("content", ""),
                    "score": score,
                }
            )
            if src and src not in source_filenames:
                source_filenames.append(src)
            if sec and sec not in sections:
                sections.append(sec)
            if cid and cid not in chunk_ids:
                chunk_ids.append(cid)

        if not results:
            return {
                "query": clean_query,
                "retrieval_status": "no_relevant_information",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": meta.get("embedding_model"),
                "error": None,
            }

        context_blocks = [
            (
                f"[Source: {r['source_filename']} | Section: {r['section']} | "
                f"Chunk: {r['chunk_id']} | Score: {r['score']:.4f}]\n{r['content']}"
            )
            for r in results
        ]

        return {
            "query": clean_query,
            "retrieval_status": "ok",
            "results": results,
            "source_filenames": source_filenames,
            "sections": sections,
            "chunk_ids": chunk_ids,
            "context_text": "\n\n---\n\n".join(context_blocks),
            "embedding_model": meta.get("embedding_model"),
            "error": None,
        }


def retrieve_travel_documents(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    vector_store_dir: Path | str = DEFAULT_VECTOR_STORE_DIR,
    embedding_provider: EmbeddingProvider | None = None,
    auto_ingest: bool = False,
) -> dict[str, Any]:
    """Convenience helper to run a single document retrieval query."""
    retriever = TravelDocumentRetriever(
        vector_store_dir=vector_store_dir,
        embedding_provider=embedding_provider,
        top_k=top_k,
        min_score=min_score,
        auto_ingest=auto_ingest,
    )
    return retriever.retrieve(query, top_k=top_k, min_score=min_score)


__all__ = [
    "DEFAULT_MIN_SCORE",
    "DEFAULT_TOP_K",
    "TravelDocumentRetriever",
    "retrieve_travel_documents",
]
