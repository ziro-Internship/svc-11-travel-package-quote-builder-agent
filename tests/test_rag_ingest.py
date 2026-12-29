"""Tests for Day 10 RAG document ingestion pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.embeddings import DeterministicHashEmbeddings
from app.rag.ingest import _resolve_safe_child, ingest_documents


def test_ingest_valid_documents_chunks_and_metadata(tmp_path: Path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "hotel_policy.md").write_text(
        "# Hotel Policy\n\n"
        "- **Document ID:** KB-TEST-001\n"
        "- **Version:** 1.2.0\n\n"
        "## Check-in Requirements\n\n"
        "Standard check-in is 2:00 PM local time. Valid photo ID is mandatory.\n\n"
        "## Check-out Rules\n\n"
        "Standard check-out is 11:00 AM local time. Late check-out depends on availability.\n",
        encoding="utf-8",
    )
    store = tmp_path / "index"
    report = ingest_documents(
        knowledge_base_dir=kb,
        vector_store_dir=store,
        chunk_size=120,
        chunk_overlap=20,
        embedding_provider=DeterministicHashEmbeddings(),
    )
    assert report["status"] == "ok"
    assert report["documents_loaded"] == 1
    assert report["chunks_created"] >= 2
    assert (store / "index.faiss").is_file()
    assert (store / "chunks.json").is_file()
    assert (store / "metadata.json").is_file()

    chunks = json.loads((store / "chunks.json").read_text(encoding="utf-8"))
    for chunk in chunks:
        assert chunk["document_id"] == "KB-TEST-001"
        assert chunk["document_title"] == "Hotel Policy"
        assert chunk["document_version"] == "1.2.0"
        assert chunk["source_filename"] == "hotel_policy.md"
        assert chunk["section"]
        assert chunk["chunk_id"].startswith("KB-TEST-001-C")


def test_ingest_handles_empty_documents_and_unsupported_files(tmp_path: Path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "valid.txt").write_text("Valid cancellation policy text.", encoding="utf-8")
    (kb / "empty.md").write_text("   \n\n  ", encoding="utf-8")
    (kb / "secret.exe").write_bytes(b"\x00\x01\x02")
    (kb / "notes.pdf").write_bytes(b"%PDF-1.4")

    report = ingest_documents(
        knowledge_base_dir=kb,
        vector_store_dir=tmp_path / "index",
        embedding_provider=DeterministicHashEmbeddings(),
    )
    assert report["status"] == "ok"
    assert report["documents_loaded"] == 1
    assert "empty.md" in report["documents_skipped_empty"]
    assert "secret.exe" in report["unsupported_files"]
    assert "notes.pdf" in report["unsupported_files"]


def test_ingest_missing_knowledge_base_handled(tmp_path: Path):
    report = ingest_documents(
        knowledge_base_dir=tmp_path / "does_not_exist",
        vector_store_dir=tmp_path / "index",
        embedding_provider=DeterministicHashEmbeddings(),
    )
    assert report["status"] == "error"
    assert report["documents_loaded"] == 0
    assert "not found" in report["error"].lower()


def test_ingest_prevents_path_traversal(tmp_path: Path):
    kb = tmp_path / "kb"
    kb.mkdir()
    with pytest.raises(ValueError, match="path traversal"):
        _resolve_safe_child(kb, "../secrets.txt")

    report = ingest_documents(
        knowledge_base_dir=str(tmp_path / "kb" / ".." / "other"),
        vector_store_dir=tmp_path / "index",
        embedding_provider=DeterministicHashEmbeddings(),
    )
    assert report["status"] == "error"
    assert "traversal" in report["error"].lower()
