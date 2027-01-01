"""Tests for Day 10 RAG document retrieval and search_travel_documents tool."""
from __future__ import annotations

import json
from pathlib import Path

from app.rag.embeddings import DeterministicHashEmbeddings
from app.rag.ingest import DEFAULT_KNOWLEDGE_BASE_DIR, ingest_documents
from app.rag.retriever import TravelDocumentRetriever, retrieve_travel_documents
from app.tools import TOOLS
from app.tools.document_search import search_travel_documents


class _BrokenEmbedder:
    model_name = "broken-embedder"
    dimension = 384
    is_deterministic_test_double = True

    def embed_documents(self, texts):
        raise RuntimeError("boom")

    def embed_query(self, text):
        raise RuntimeError("simulated embedding failure")


def _build_index(tmp_path: Path) -> tuple[Path, DeterministicHashEmbeddings]:
    embedder = DeterministicHashEmbeddings()
    index_dir = tmp_path / "rag_index"
    report = ingest_documents(
        knowledge_base_dir=DEFAULT_KNOWLEDGE_BASE_DIR,
        vector_store_dir=index_dir,
        embedding_provider=embedder,
    )
    assert report["status"] == "ok"
    return index_dir, embedder


def test_retrieve_relevant_policy_with_sources_and_top_k(tmp_path: Path):
    index_dir, embedder = _build_index(tmp_path)
    res = retrieve_travel_documents(
        "What is the cancellation and refund policy timeline?",
        top_k=2,
        vector_store_dir=index_dir,
        embedding_provider=embedder,
    )
    assert res["retrieval_status"] == "ok"
    assert 1 <= len(res["results"]) <= 2
    assert "cancellation_refund_policy.md" in res["source_filenames"]
    for item in res["results"]:
        assert isinstance(item["score"], float)
        assert item["chunk_id"]
        assert item["section"]


def test_irrelevant_query_and_empty_query_handled_safely(tmp_path: Path):
    index_dir, embedder = _build_index(tmp_path)

    empty_res = retrieve_travel_documents(
        "   ",
        vector_store_dir=index_dir,
        embedding_provider=embedder,
    )
    assert empty_res["retrieval_status"] == "invalid_query"
    assert empty_res["results"] == []

    irrelevant = retrieve_travel_documents(
        "quantum superconductivity banana spacecraft xylophone",
        top_k=3,
        min_score=0.5,
        vector_store_dir=index_dir,
        embedding_provider=embedder,
    )
    assert irrelevant["retrieval_status"] == "no_relevant_information"
    assert irrelevant["results"] == []


def test_missing_index_and_retrieval_failure_handled(tmp_path: Path):
    missing = retrieve_travel_documents(
        "What is the check-in time?",
        vector_store_dir=tmp_path / "missing_index",
        embedding_provider=DeterministicHashEmbeddings(),
    )
    assert missing["retrieval_status"] == "index_missing"
    assert missing["results"] == []

    index_dir, _ = _build_index(tmp_path)
    retriever = TravelDocumentRetriever(
        vector_store_dir=index_dir,
        embedding_provider=_BrokenEmbedder(),
    )
    failed = retriever.retrieve("hotel check-in policy")
    assert failed["retrieval_status"] == "error"
    assert "simulated embedding failure" in failed["error"]


def test_search_travel_documents_tool_is_registered_and_read_only():
    names = {t.name for t in TOOLS}
    assert "search_travel_documents" in names
    raw = search_travel_documents.invoke({"query": "hotel check-in", "top_k": 2})
    parsed = json.loads(raw)
    assert "retrieval_status" in parsed
    assert "source_filenames" in parsed
    # Ensure no absolute Windows/POSIX paths leak
    assert "Users" not in raw


def test_auto_ingest_builds_missing_index_for_fresh_clone(tmp_path: Path):
    fresh_dir = tmp_path / "fresh_rag_index"
    assert not fresh_dir.exists()

    res = retrieve_travel_documents(
        "What is the cancellation policy?",
        top_k=2,
        vector_store_dir=fresh_dir,
        embedding_provider=DeterministicHashEmbeddings(),
        auto_ingest=True,
    )
    assert res["retrieval_status"] == "ok"
    assert (fresh_dir / "index.faiss").is_file()
    assert (fresh_dir / "chunks.json").is_file()
    assert (fresh_dir / "metadata.json").is_file()
    assert "cancellation_refund_policy.md" in res["source_filenames"]
