"""Document ingestion CLI for the SVC-11 Travel Knowledge Base (Day 10).

Usage:
    python -m scripts.ingest_documents
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from app.rag.ingest import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_KNOWLEDGE_BASE_DIR,
    DEFAULT_VECTOR_STORE_DIR,
    ingest_documents,
)


def main() -> int:
    result = ingest_documents(
        knowledge_base_dir=Path(DEFAULT_KNOWLEDGE_BASE_DIR),
        vector_store_dir=Path(DEFAULT_VECTOR_STORE_DIR),
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    print("=== SVC-11 Knowledge Base Ingestion Report ===")
    print(f"Status              : {result.get('status')}")
    print(f"Documents loaded    : {result.get('documents_loaded')}")
    print(f"Skipped (empty)     : {result.get('documents_skipped_empty')}")
    print(f"Unsupported files   : {result.get('unsupported_files')}")
    print(f"Chunks created      : {result.get('chunks_created')}")
    print(f"Embedding model     : {result.get('embedding_model')}")
    print(f"Embedding dimension : {result.get('embedding_dimension')}")
    print(f"Deterministic mode  : {result.get('is_deterministic_test_double')}")
    print(f"Vector store path   : {result.get('vector_store_dir')}")
    if result.get("error"):
        print(f"Error               : {result.get('error')}")
    print("\nJSON summary:")
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
