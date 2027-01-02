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
import math
import re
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

NO_EVIDENCE_MESSAGE = (
    "I could not find relevant information about this specific policy in our available "
    "travel agency documents. Please contact the travel agency for confirmation."
)

_COMPOUND_SPLIT_RE = re.compile(r"\s*(?:;|\band\b|\bor\b|\?)\s*", re.I)

_RAG_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "explain", "for", "from", "get",
        "give", "had", "has", "have", "help", "her", "here", "his", "how", "if",
        "in", "into", "is", "it", "its", "just", "kindly", "know", "let", "list",
        "make", "may", "me", "might", "must", "my", "need", "of", "on", "only",
        "onto", "or", "our", "please", "provide", "put", "shall", "should", "show",
        "some", "tell", "that", "the", "their", "there", "these", "they", "this",
        "those", "to", "upon", "very", "want", "was", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
        "about", "all", "also", "any", "both", "more", "most", "much", "many",
    }
)

# Generic travel/policy terms that appear in both supported and unsupported queries.
# Sharing ONLY these words is insufficient when specific topic terms are absent.
_GENERIC_POLICY_TERMS = frozenset(
    {
        "accepted", "adult", "adults", "after", "agency", "allowed", "amount",
        "applicable", "available", "back", "before", "between", "book", "booked",
        "booking", "bookings", "cancel", "canceled", "cancellation", "cancellations",
        "cancelled", "change", "changes", "charge", "charges", "check", "child",
        "children", "claim", "claims", "company", "condition", "conditions", "cost",
        "costs", "cover", "coverage", "covered", "covers", "customer", "customers",
        "damage", "damages", "date", "dates", "day", "days", "detail", "details",
        "during", "exclude", "excluded", "exclusions", "family", "fee", "fees",
        "first", "full", "general", "group", "guest", "guests", "guideline",
        "guidelines", "hotel", "hotels", "hour", "hours", "include", "included",
        "inclusions", "info", "information", "insurance", "insured", "last",
        "member", "members", "modify", "money", "new", "night", "nights", "offer",
        "offered", "old", "option", "options", "package", "packages", "paid",
        "partial", "pay", "payment", "payments", "per", "policy", "policies",
        "possible", "price", "prices", "pricing", "procedure", "procedures",
        "process", "processing", "rate", "rates", "refund", "refundable", "refunds",
        "request", "requests", "require", "required", "requirement", "requirements",
        "room", "rooms", "rule", "rules", "service", "services", "standard", "status",
        "stay", "stays", "support", "supported", "term", "terms", "ticket", "tickets",
        "time", "times", "timing", "timings", "tour", "tours", "transport",
        "transportation", "travel", "traveler", "travelers", "traveller", "travellers",
        "trip", "trips", "update", "updates", "vehicle", "vehicles", "within",
        "without", "compensation",
    }
)

# Very broad meta-terms that never alone justify a policy answer in Case B.
_META_POLICY_TERMS = frozenset(
    {
        "agency", "applicable", "available", "company", "customer", "customers",
        "detail", "details", "general", "guideline", "guidelines", "info",
        "information", "option", "options", "policy", "policies", "procedure",
        "procedures", "process", "require", "required", "requirement", "requirements",
        "rule", "rules", "service", "services", "standard", "term", "terms",
        "travel", "package", "packages", "trip", "trips", "tour", "tours",
    }
)


def _is_valid_score(value: Any) -> bool:
    """Return True only when value is a finite real number (excluding bool)."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _safe_threshold(min_score: Any, default: float = DEFAULT_MIN_SCORE) -> float:
    """Validate similarity threshold, falling back to default if invalid."""
    if _is_valid_score(min_score):
        return float(min_score)
    return float(default)


def _normalize_text_for_match(text: str) -> str:
    """Normalize compound travel terms so hyphenated/spaced variants match consistently."""
    lower = (text or "").lower()
    lower = re.sub(r"\bcheck[\s-]+in\b", "checkin", lower)
    lower = re.sub(r"\bcheck[\s-]+out\b", "checkout", lower)
    lower = re.sub(r"\bre[\s-]+quot(?:e|es|ed|ing)\b", "requote", lower)
    lower = re.sub(r"\bpick[\s-]+up\b", "pickup", lower)
    lower = re.sub(r"\bdrop[\s-]+off\b", "dropoff", lower)
    lower = re.sub(r"\bnon[\s-]+refundable\b", "nonrefundable", lower)
    lower = re.sub(r"\binclus(?:ion|ions)\b", "include", lower)
    lower = re.sub(r"\bexclus(?:ion|ions)\b", "exclude", lower)
    return lower


def _simple_stem(token: str) -> str:
    """Lightweight deterministic stemmer for English policy terms."""
    t = token.lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    if t.endswith("ation") and len(t) > 7:
        return t[:-5]
    if t.endswith("ing") and len(t) > 5:
        base = t[:-3]
        return base[:-1] if len(base) >= 3 and base[-1] == base[-2] else base
    if t.endswith("es") and len(t) > 4:
        return t[:-2]
    if t.endswith("ed") and len(t) > 4:
        base = t[:-2]
        return base[:-1] if len(base) >= 3 and base[-1] == base[-2] else base
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def _extract_tokens(text: str) -> list[str]:
    norm = _normalize_text_for_match(text)
    raw = re.findall(r"[a-z0-9]+", norm)
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        if len(tok) < 3 and tok not in {"id", "ac"}:
            continue
        if tok in _RAG_STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def is_metadata_overview_chunk(item: dict[str, Any]) -> bool:
    """Detect boilerplate Overview/header chunks containing only doc metadata & disclaimer."""
    section = str(item.get("section") or "").strip().lower()
    content = str(item.get("content") or "")
    if section == "overview":
        return True
    if "**Document ID:**" in content and len(content) < 600:
        return True
    return False


def _token_in_chunk_tokens(token: str, chunk_tokens: set[str], chunk_stems: set[str]) -> bool:
    if token in chunk_tokens:
        return True
    stem = _simple_stem(token)
    if len(stem) >= 3 and stem in chunk_stems:
        return True
    if len(stem) >= 5:
        for ct in chunk_tokens:
            if ct.startswith(stem) and len(ct) - len(stem) <= 5:
                return True
    return False


def _chunk_token_sets(item: dict[str, Any]) -> tuple[set[str], set[str]]:
    text = f"{item.get('document_title', '')} {item.get('section', '')} {item.get('content', '')}"
    norm = _normalize_text_for_match(text)
    tokens = {t for t in re.findall(r"[a-z0-9]+", norm) if len(t) >= 2}
    stems = {_simple_stem(t) for t in tokens}
    return tokens, stems


def validate_retrieval_evidence(
    query: str,
    results: list[dict[str, Any]],
    *,
    min_score: float = DEFAULT_MIN_SCORE,
) -> dict[str, Any]:
    """Validate retrieved chunks for score validity and specific-topic evidence sufficiency.

    Distinguishes generic travel/policy keyword overlap (e.g., 'refund', 'insurance',
    'travel', 'hotel') from actual supporting evidence for the requested policy topic.
    """
    threshold = _safe_threshold(min_score)
    valid_candidates: list[dict[str, Any]] = []
    for item in results or []:
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        if not _is_valid_score(score):
            continue
        if float(score) < threshold:
            continue
        valid_candidates.append(item)

    if not valid_candidates:
        return {
            "is_sufficient": False,
            "relevant_results": [],
            "supported_terms": [],
            "unsupported_terms": [],
            "unsupported_clauses": [],
            "retrieval_status": "no_relevant_information",
        }

    substantive = [r for r in valid_candidates if not is_metadata_overview_chunk(r)]
    pool = substantive if substantive else valid_candidates

    q_tokens = _extract_tokens(query)
    if not q_tokens:
        return {
            "is_sufficient": False,
            "relevant_results": [],
            "supported_terms": [],
            "unsupported_terms": [],
            "unsupported_clauses": [],
            "retrieval_status": "no_relevant_information",
        }

    specific_terms = [t for t in q_tokens if t not in _GENERIC_POLICY_TERMS]
    generic_terms = [t for t in q_tokens if t in _GENERIC_POLICY_TERMS]
    core_generic_terms = [t for t in generic_terms if t not in _META_POLICY_TERMS]

    chunk_meta: list[tuple[dict[str, Any], set[str], set[str]]] = [
        (item, *_chunk_token_sets(item)) for item in pool
    ]

    # Case A: Query contains specific discriminating topic terms.
    if specific_terms:
        supported_specific: set[str] = set()
        scored_chunks: list[tuple[int, int, float, dict[str, Any]]] = []
        for item, c_tokens, c_stems in chunk_meta:
            spec_hits = sum(
                1 for t in specific_terms if _token_in_chunk_tokens(t, c_tokens, c_stems)
            )
            gen_hits = sum(
                1 for t in core_generic_terms if _token_in_chunk_tokens(t, c_tokens, c_stems)
            )
            for t in specific_terms:
                if _token_in_chunk_tokens(t, c_tokens, c_stems):
                    supported_specific.add(t)
            if spec_hits > 0:
                scored_chunks.append((spec_hits, gen_hits, float(item["score"]), item))

        unsupported_specific = [t for t in specific_terms if t not in supported_specific]

        if unsupported_specific:
            # Check for multi-topic compound query where at least one clause is supported
            # (either by specific terms or by core generic policy terms like "cancellation")
            # and another clause asks about an unsupported specific topic.
            raw_clauses = [c.strip() for c in _COMPOUND_SPLIT_RE.split(query or "") if c.strip()]
            supported_clause_chunks: list[dict[str, Any]] = []
            unsupported_clauses: list[str] = []
            has_supported_clause = False
            if len(raw_clauses) >= 2:
                for clause in raw_clauses:
                    c_qtokens = _extract_tokens(clause)
                    if not c_qtokens:
                        continue
                    c_spec = [t for t in c_qtokens if t not in _GENERIC_POLICY_TERMS]
                    c_core_gen = [t for t in c_qtokens if t in _GENERIC_POLICY_TERMS and t not in _META_POLICY_TERMS]
                    if c_spec and all(t in supported_specific for t in c_spec):
                        has_supported_clause = True
                        for item, ct, cs in chunk_meta:
                            if any(_token_in_chunk_tokens(t, ct, cs) for t in c_spec):
                                if item not in supported_clause_chunks:
                                    supported_clause_chunks.append(item)
                    elif not c_spec and c_core_gen:
                        clause_hits = [
                            item
                            for item, ct, cs in chunk_meta
                            if any(_token_in_chunk_tokens(t, ct, cs) for t in c_core_gen)
                        ]
                        if clause_hits:
                            has_supported_clause = True
                            for item in clause_hits:
                                if item not in supported_clause_chunks:
                                    supported_clause_chunks.append(item)
                        else:
                            unsupported_clauses.append(clause)
                    elif c_spec and any(t not in supported_specific for t in c_spec):
                        unsupported_clauses.append(clause)

            if has_supported_clause and supported_clause_chunks and unsupported_clauses:
                return {
                    "is_sufficient": True,
                    "relevant_results": supported_clause_chunks[:3],
                    "supported_terms": sorted(supported_specific),
                    "unsupported_terms": unsupported_specific,
                    "unsupported_clauses": unsupported_clauses,
                    "retrieval_status": "ok",
                }

            return {
                "is_sufficient": False,
                "relevant_results": [],
                "supported_terms": sorted(supported_specific),
                "unsupported_terms": unsupported_specific,
                "unsupported_clauses": [],
                "retrieval_status": "no_relevant_information",
            }

        scored_chunks.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return {
            "is_sufficient": True,
            "relevant_results": [x[3] for x in scored_chunks[:3]],
            "supported_terms": sorted(supported_specific),
            "unsupported_terms": [],
            "unsupported_clauses": [],
            "retrieval_status": "ok",
        }

    # Case B: Pure generic policy query (e.g., "What is the cancellation policy?").
    if not core_generic_terms:
        return {
            "is_sufficient": False,
            "relevant_results": [],
            "supported_terms": [],
            "unsupported_terms": [],
            "unsupported_clauses": [],
            "retrieval_status": "no_relevant_information",
        }

    scored_generic: list[tuple[int, float, dict[str, Any]]] = []
    for item, c_tokens, c_stems in chunk_meta:
        hits = sum(
            1 for t in core_generic_terms if _token_in_chunk_tokens(t, c_tokens, c_stems)
        )
        if hits > 0:
            scored_generic.append((hits, float(item["score"]), item))

    if not scored_generic:
        return {
            "is_sufficient": False,
            "relevant_results": [],
            "supported_terms": [],
            "unsupported_terms": core_generic_terms,
            "unsupported_clauses": [],
            "retrieval_status": "no_relevant_information",
        }

    scored_generic.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top_source = str(scored_generic[0][2].get("source_filename") or "")
    kept: list[dict[str, Any]] = []
    for hits, _score, item in scored_generic:
        same_doc = bool(top_source and str(item.get("source_filename") or "") == top_source)
        if same_doc or hits >= min(2, len(core_generic_terms)):
            kept.append(item)
        if len(kept) >= 3:
            break

    return {
        "is_sufficient": True,
        "relevant_results": kept,
        "supported_terms": sorted(core_generic_terms),
        "unsupported_terms": [],
        "unsupported_clauses": [],
        "retrieval_status": "ok",
    }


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
        threshold = _safe_threshold(self.min_score if min_score is None else min_score)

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
            # Search a broader candidate pool so boilerplate Overview chunks or hash collisions
            # do not hide the genuinely relevant policy section; final results are capped at k.
            search_k = min(max(k * 3, 12), int(index.ntotal))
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

        raw_candidates: list[dict[str, Any]] = []
        for score_val, idx_val in zip(scores[0], indices[0]):
            if idx_val < 0 or idx_val >= len(chunks):
                continue
            if not _is_valid_score(score_val):
                continue
            score = round(float(score_val), 4)
            if score < threshold:
                continue
            chunk = chunks[int(idx_val)]
            src = str(chunk.get("source_filename", ""))
            sec = str(chunk.get("section", ""))
            cid = str(chunk.get("chunk_id", ""))
            raw_candidates.append(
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

        evidence = validate_retrieval_evidence(
            clean_query,
            raw_candidates,
            min_score=threshold,
        )
        results = list(evidence["relevant_results"])[:k]
        unsupported_clauses = list(evidence.get("unsupported_clauses") or [])

        if not evidence["is_sufficient"] or not results:
            return {
                "query": clean_query,
                "retrieval_status": "no_relevant_information",
                "results": [],
                "source_filenames": [],
                "sections": [],
                "chunk_ids": [],
                "context_text": "",
                "embedding_model": meta.get("embedding_model"),
                "unsupported_clauses": [],
                "error": None,
            }

        source_filenames: list[str] = []
        sections: list[str] = []
        chunk_ids: list[str] = []
        for r in results:
            src = str(r.get("source_filename") or "")
            sec = str(r.get("section") or "")
            cid = str(r.get("chunk_id") or "")
            if src and src not in source_filenames:
                source_filenames.append(src)
            if sec and sec not in sections:
                sections.append(sec)
            if cid and cid not in chunk_ids:
                chunk_ids.append(cid)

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
            "unsupported_clauses": unsupported_clauses,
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
    "NO_EVIDENCE_MESSAGE",
    "TravelDocumentRetriever",
    "is_metadata_overview_chunk",
    "retrieve_travel_documents",
    "validate_retrieval_evidence",
]
