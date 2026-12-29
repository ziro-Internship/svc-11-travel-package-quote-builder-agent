"""RAG package for SVC-11 Travel Package Quote Builder Agent (Day 10)."""
from app.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DeterministicHashEmbeddings,
    EmbeddingProvider,
    SentenceTransformerEmbeddings,
    get_embedding_provider,
)
from app.rag.ingest import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_KNOWLEDGE_BASE_DIR,
    DEFAULT_VECTOR_STORE_DIR,
    SUPPORTED_EXTENSIONS,
    ingest_documents,
    load_knowledge_base_documents,
)
from app.rag.retriever import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    TravelDocumentRetriever,
    retrieve_travel_documents,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_KNOWLEDGE_BASE_DIR",
    "DEFAULT_MIN_SCORE",
    "DEFAULT_TOP_K",
    "DEFAULT_VECTOR_STORE_DIR",
    "DeterministicHashEmbeddings",
    "EmbeddingProvider",
    "SUPPORTED_EXTENSIONS",
    "SentenceTransformerEmbeddings",
    "TravelDocumentRetriever",
    "get_embedding_provider",
    "ingest_documents",
    "load_knowledge_base_documents",
    "retrieve_travel_documents",
]
