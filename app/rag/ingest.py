"""Document ingestion pipeline for the SVC-11 Travel Knowledge Base (Day 10).

Features:
- Loads Markdown (`.md`) and plain-text (`.txt`) documents from an approved
  `knowledge_base/` directory only (prevents path traversal).
- Handles empty documents and unsupported file extensions safely.
- Extracts structured metadata: Document ID, Document Title, Version, Section,
  Source Filename, and Chunk ID.
- Normalizes text and chunks using `RecursiveCharacterTextSplitter`.
- Stores FAISS float32 vectors in `index.faiss` and chunk metadata in plain
  JSON (`chunks.json`, `metadata.json`) — avoiding unsafe pickle deserialization.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.embeddings import EmbeddingProvider, get_embedding_provider

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
DEFAULT_VECTOR_STORE_DIR = PROJECT_ROOT / "outputs" / "rag_index"

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt"})
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

_TITLE_RE = re.compile(r"^#\s+(.+)$", re.M)
_DOC_ID_RE = re.compile(r"\*\*Document ID:\*\*\s*([^\r\n]+)", re.I)
_VERSION_RE = re.compile(r"\*\*Version:\*\*\s*([^\r\n]+)", re.I)
_SECTION_RE = re.compile(r"^##\s+(.+)$", re.M)


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _resolve_safe_kb_dir(knowledge_base_dir: Path | str) -> Path:
    base = Path(knowledge_base_dir)
    if ".." in str(knowledge_base_dir).replace("\\", "/").split("/"):
        raise ValueError(f"Path traversal is not permitted in knowledge_base_dir: {knowledge_base_dir!r}")
    return base.resolve()


def _resolve_safe_child(base_dir: Path, filename: str) -> Path:
    if "\x00" in filename or ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid filename (path traversal blocked): {filename!r}")
    candidate = (base_dir / filename).resolve()
    if not candidate.is_relative_to(base_dir):
        raise ValueError(f"File '{filename}' escapes approved directory '{base_dir}'.")
    return candidate


def _extract_document_metadata(text: str, filename: str) -> dict[str, str]:
    title_match = _TITLE_RE.search(text)
    doc_id_match = _DOC_ID_RE.search(text)
    version_match = _VERSION_RE.search(text)

    stem = Path(filename).stem
    return {
        "document_title": title_match.group(1).strip() if title_match else stem.replace("_", " ").title(),
        "document_id": doc_id_match.group(1).strip() if doc_id_match else stem.upper(),
        "document_version": version_match.group(1).strip() if version_match else "1.0.0",
        "source_filename": filename,
    }


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split a Markdown document into (section_heading, section_body) tuples."""
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return [("Overview", text.strip())]

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("Overview", preamble))

    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    return sections


def load_knowledge_base_documents(
    knowledge_base_dir: Path | str = DEFAULT_KNOWLEDGE_BASE_DIR,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Load supported documents from `knowledge_base_dir`.

    Returns `(loaded_documents, skipped_empty_files, unsupported_files)`.
    """
    kb_dir = _resolve_safe_kb_dir(knowledge_base_dir)
    if not kb_dir.exists() or not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: '{kb_dir.name}'.")

    loaded: list[dict[str, Any]] = []
    skipped_empty: list[str] = []
    unsupported: list[str] = []

    for entry in sorted(kb_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        safe_path = _resolve_safe_child(kb_dir, entry.name)
        if safe_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            unsupported.append(entry.name)
            continue
        raw_text = safe_path.read_text(encoding="utf-8", errors="replace")
        normalized = _normalize_text(raw_text)
        if not normalized:
            skipped_empty.append(entry.name)
            continue
        meta = _extract_document_metadata(normalized, entry.name)
        loaded.append({"content": normalized, "metadata": meta})

    return loaded, skipped_empty, unsupported


def chunk_documents(
    documents: list[dict[str, Any]],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split documents into section-aware chunks using RecursiveCharacterTextSplitter."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for doc in documents:
        base_meta = dict(doc["metadata"])
        sections = _split_markdown_sections(doc["content"])
        doc_chunk_idx = 0
        for section_name, section_text in sections:
            split_texts = splitter.split_text(section_text)
            for piece in split_texts:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                doc_chunk_idx += 1
                chunk_id = f"{base_meta['document_id']}-C{doc_chunk_idx:03d}"
                enriched_text = (
                    f"Document: {base_meta['document_title']} | "
                    f"Section: {section_name}\n{cleaned}"
                )
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "content": enriched_text,
                        "raw_content": cleaned,
                        "document_id": base_meta["document_id"],
                        "document_title": base_meta["document_title"],
                        "source_filename": base_meta["source_filename"],
                        "section": section_name,
                        "document_version": base_meta["document_version"],
                    }
                )
    return chunks


def ingest_documents(
    *,
    knowledge_base_dir: Path | str = DEFAULT_KNOWLEDGE_BASE_DIR,
    vector_store_dir: Path | str = DEFAULT_VECTOR_STORE_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_provider: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    """Load, chunk, embed, and persist the FAISS vector index without pickle."""
    try:
        docs, skipped_empty, unsupported = load_knowledge_base_documents(knowledge_base_dir)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "documents_loaded": 0,
            "documents_skipped_empty": [],
            "unsupported_files": [],
            "chunks_created": 0,
            "embedding_model": None,
            "embedding_dimension": 0,
            "vector_store_dir": str(vector_store_dir),
        }

    if not docs:
        return {
            "status": "empty",
            "error": "No non-empty supported documents found for ingestion.",
            "documents_loaded": 0,
            "documents_skipped_empty": skipped_empty,
            "unsupported_files": unsupported,
            "chunks_created": 0,
            "embedding_model": None,
            "embedding_dimension": 0,
            "vector_store_dir": str(vector_store_dir),
        }

    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return {
            "status": "empty",
            "error": "Documents produced zero chunks.",
            "documents_loaded": len(docs),
            "documents_skipped_empty": skipped_empty,
            "unsupported_files": unsupported,
            "chunks_created": 0,
            "embedding_model": None,
            "embedding_dimension": 0,
            "vector_store_dir": str(vector_store_dir),
        }

    provider = embedding_provider if embedding_provider is not None else get_embedding_provider()
    texts = [c["content"] for c in chunks]
    vectors = provider.embed_documents(texts)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    dim = int(vectors.shape[1])
    # Inner product over L2-normalized vectors yields exact cosine similarity.
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    out_dir = Path(vector_store_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / "index.faiss"))
    (out_dir / "chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    meta = {
        "embedding_model": provider.model_name,
        "embedding_dimension": dim,
        "is_deterministic_test_double": bool(getattr(provider, "is_deterministic_test_double", False)),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "documents_skipped_empty": skipped_empty,
        "unsupported_files": unsupported,
        "index_type": "faiss.IndexFlatIP",
        "similarity_metric": "cosine_similarity_via_l2_normalized_ip",
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "status": "ok",
        **meta,
        "vector_store_dir": str(out_dir),
    }


__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_KNOWLEDGE_BASE_DIR",
    "DEFAULT_VECTOR_STORE_DIR",
    "SUPPORTED_EXTENSIONS",
    "chunk_documents",
    "ingest_documents",
    "load_knowledge_base_documents",
]
