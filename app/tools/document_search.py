"""Read-only LangChain tool for searching the synthetic travel knowledge base (Day 10).

Does not expose private filesystem paths, API credentials, or configuration secrets.
Never modifies state, sends messages, creates payment links, or grants approval.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.rag.embeddings import EmbeddingProvider
from app.rag.ingest import DEFAULT_VECTOR_STORE_DIR
from app.rag.retriever import DEFAULT_MIN_SCORE, DEFAULT_TOP_K, retrieve_travel_documents


class DocumentSearchInput(BaseModel):
    """Validated input schema for `search_travel_documents`."""

    query: str = Field(
        min_length=1,
        max_length=1000,
        description="Policy, booking, hotel, transport, payment, or FAQ question to search.",
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=10,
        description="Maximum number of relevant document chunks to retrieve (1-10).",
    )


def search_travel_documents_data(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    vector_store_dir: Path | str = DEFAULT_VECTOR_STORE_DIR,
    embedding_provider: EmbeddingProvider | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    auto_ingest: bool | None = None,
) -> dict[str, Any]:
    """Programmatic read-only retrieval helper used by tools and LangGraph nodes.

    When using the default ``outputs/rag_index`` directory (which is gitignored on
    fresh clones), automatically builds the FAISS index from ``knowledge_base/``
    if it does not exist yet. Callers passing custom directories get ``index_missing``
    unless ``auto_ingest=True`` is explicitly provided.
    """
    should_auto_ingest = (
        auto_ingest
        if auto_ingest is not None
        else Path(vector_store_dir).resolve() == Path(DEFAULT_VECTOR_STORE_DIR).resolve()
    )
    return retrieve_travel_documents(
        query=query,
        top_k=top_k,
        min_score=min_score,
        vector_store_dir=vector_store_dir,
        embedding_provider=embedding_provider,
        auto_ingest=should_auto_ingest,
    )


@tool("search_travel_documents", args_schema=DocumentSearchInput)
def search_travel_documents(query: str, top_k: int = DEFAULT_TOP_K) -> str:
    """Search synthetic travel agency policy documents (booking, cancellation, hotel, transport, payment, FAQ).

    Read-only tool. Structured CSV datasets and `calc_package_price` remain the
    authoritative sources for rates, taxes, and final package prices.
    """
    result = search_travel_documents_data(query=query, top_k=top_k)
    safe_payload = {
        "retrieval_status": result["retrieval_status"],
        "query": result["query"],
        "results": result["results"],
        "source_filenames": result["source_filenames"],
        "sections": result["sections"],
        "chunk_ids": result["chunk_ids"],
        "error": result["error"],
    }
    return json.dumps(safe_payload, ensure_ascii=False)


__all__ = ["DocumentSearchInput", "search_travel_documents", "search_travel_documents_data"]
