"""HTTP API & Web Chat Channel for TravelQuote AI (SVC-11, Days 9 & 12).

Run:
    python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

Preserves existing endpoints:
- GET  /health
- POST /chat
- POST /approve

Adds web chat channel & protected admin endpoints:
- GET  /                                 Customer web chat interface (TravelQuote AI)
- GET  /admin                            Protected travel agency approval panel (auth gate UI)
- GET  /static/*                         Frontend CSS and JavaScript assets (never outputs/)
- POST /api/sessions                     Create an isolated customer conversation session
- GET  /api/sessions/{thread_id}         Read owned session status & quotation summary
- POST /api/admin/login                  Authenticate agency staff using ADMIN_API_TOKEN
- POST /api/admin/logout                 End admin session
- GET  /api/admin/quotations             List pending/reviewed quotations (admin auth required)
- GET  /api/admin/quotations/{id}/pdf    Staff review PDF access (admin auth required)
- GET  /api/quotes/{id}/pdf              Controlled customer/staff PDF download
- POST /api/admin/payments/authorize     Separate mock payment authorization (admin auth required)

Security notes:
- Admin authorization fails closed (HTTP 503) if ADMIN_API_TOKEN is not configured.
- Ordinary customer chat messages can never grant human approval.
- Browser localStorage is never used for credentials or sensitive customer data.
- `MemorySaver`, `_SESSION_OWNERS`, and `_QUOTATION_INDEX` are process-local
  demonstration stores. Production deployments must use persistent databases,
  centralized session stores, and OAuth/JWT/SSO with RBAC.
"""
from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from app.graph import build_graph, build_travel_graph
from app.guardrails import (
    AUDIT_LOGGER,
    MAX_MESSAGE_CHARS,
    MAX_THREAD_ID_CHARS,
    MAX_TRIP_DAYS,
    detect_prompt_injection_signals,
)
from app.llm import extract_text_content, extract_traveller_details
from app.nodes import (
    _filter_relevant_rag_results,
    _format_grounded_rag_answer,
    classify_intent,
    classify_user_intent,
    handle_general_travel_question,
    handle_hotel_preference_update,
    handle_hotel_rate_search,
    handle_hotel_search,
    handle_itinerary_request,
    handle_sightseeing_search,
    handle_transport_search,
    handle_traveller_count_update,
)
from app.state import create_initial_state
from app.tools.database_lookup import (
    DEFAULT_DATA_DIR,
    find_destination_in_text,
    get_active_destination_names,
    match_active_destination,
    suggest_close_destinations,
)
from app.tools.document_search import search_travel_documents_data
from app.tools.messaging import ApprovalRegistry, TRUSTED_APPROVALS, is_approval_expired
from app.tools.pdf_generator import DEFAULT_OUTPUT_DIR

load_dotenv()

logger = logging.getLogger("travelquote.api")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = DEFAULT_DATA_DIR
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
APPROVAL_REGISTRY: ApprovalRegistry = TRUSTED_APPROVALS

SESSION_COOKIE_NAME = "tq_session"
CSRF_COOKIE_NAME = "tq_csrf"
ADMIN_COOKIE_NAME = "tq_admin_session"
ADMIN_TOKEN_ENV = "ADMIN_API_TOKEN"

_SAFE_QUOTE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,99}$")
_TRAVEL_KEYWORDS_RE = re.compile(
    r"\b(trip|tour|travel|itinerary|quote|quotation|package|hotel|munnar|alleppey|goa|ooty|jaipur|"
    r"manali|coorg|udaipur|darjeeling|kodaikanal|kerala|transport|transportation|cab|suv|sedan|"
    r"policy|policies|cancel|cancellation|refund|reschedul\w*|check[- ]?in|check[- ]?out|"
    r"inclusion\w*|exclusion\w*|luggage|baggage|payment\s+procedure\w*|deposit|receipt\w*|"
    r"booking\s+procedure\w*|guideline\w*|faq)\b",
    re.I,
)
_ALLOWED_APPROVAL_DECISIONS = frozenset({"approve", "revise", "reject"})

SYNTHETIC_DATA_NOTICE = (
    "Rates, attractions, policies, and quotations are generated from synthetic "
    "demonstration data and do not represent live supplier availability or real bookings."
)

# Process-local registries (documented demonstration limitation)
_ACTIVE_TRAVEL_THREADS: set[str] = set()
_SESSION_OWNERS: dict[str, str] = {}          # thread_id -> owner session_token
_SESSION_CSRF_TOKENS: dict[str, str] = {}     # session_token -> csrf_token
_ADMIN_SESSIONS: dict[str, dict[str, Any]] = {}  # admin_session_token -> metadata
_QUOTATION_INDEX: dict[str, dict[str, Any]] = {}  # f"{quote_id}:v{version}" -> record


app = FastAPI(
    title="TravelQuote AI API",
    description="Web chat channel and protected approval API for SVC-11 Travel Package Quote Builder Agent.",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

graph = build_graph()
travel_graph = build_travel_graph()


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=MAX_THREAD_ID_CHARS)
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _SAFE_THREAD_ID_RE.fullmatch(cleaned):
            raise ValueError("Invalid thread_id format.")
        return cleaned

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or whitespace only.")
        if "\x00" in value:
            raise ValueError("Message contains invalid null characters.")
        return cleaned


class ApproveIn(BaseModel):
    """Approval request payload.

    Travel quotation approvals strictly require server-side admin authentication
    via ADMIN_API_TOKEN (fail closed when unconfigured).
    """

    thread_id: str = Field(min_length=1, max_length=MAX_THREAD_ID_CHARS)
    approve: bool | None = None
    decision: str | None = None  # "approve" | "revise" | "reject"
    approved_by: str = Field(default="authorized_agency_staff", min_length=1, max_length=100)
    feedback: str | None = Field(default=None, max_length=2000)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _SAFE_THREAD_ID_RE.fullmatch(cleaned):
            raise ValueError("Invalid thread_id format.")
        return cleaned


class AdminLoginIn(BaseModel):
    token: str = Field(min_length=1, max_length=256)
    reviewer_name: str = Field(default="Travel Agency Reviewer", min_length=1, max_length=100)


class PaymentAuthorizeIn(BaseModel):
    quote_id: str = Field(min_length=1, max_length=64)
    quote_version: int = Field(ge=1)
    authorized_by: str = Field(default="authorized_agency_staff", min_length=1, max_length=100)


# ---------------------------------------------------------------------------
# Security Middleware & Safe Exception Handlers
# ---------------------------------------------------------------------------

@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    path = request.url.path
    if path.startswith("/api/") or path in {"/chat", "/approve"}:
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
    safe_errors = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()) if part != "body")
        safe_errors.append(f"{loc}: {err.get('msg', 'Invalid input')}" if loc else err.get("msg", "Invalid input"))
    return JSONResponse(
        status_code=422,
        content={"detail": safe_errors or ["Invalid request payload."]},
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error while processing %s %s", request.method, request.url.path)
    AUDIT_LOGGER.record(
        "backend_error",
        "failed",
        "UNHANDLED_EXCEPTION",
        details={"path": request.url.path, "error_type": type(exc).__name__},
    )
    return JSONResponse(
        status_code=500,
        content={
            "error_code": "INTERNAL_ERROR",
            "detail": "An internal error occurred while processing your request. Please try again.",
        },
    )


# ---------------------------------------------------------------------------
# Session Ownership & Admin Auth Helpers
# ---------------------------------------------------------------------------

def _get_configured_admin_token() -> str:
    return (os.getenv(ADMIN_TOKEN_ENV) or "").strip()


def _extract_session_token(request: Request) -> str | None:
    header_tok = (request.headers.get("X-Session-Token") or "").strip()
    if header_tok:
        return header_tok
    cookie_tok = (request.cookies.get(SESSION_COOKIE_NAME) or "").strip()
    return cookie_tok or None


def _is_cookie_session_request(request: Request) -> bool:
    return not (request.headers.get("X-Session-Token") or "").strip() and bool(
        (request.cookies.get(SESSION_COOKIE_NAME) or "").strip()
    )


def _verify_csrf_for_cookie_session(request: Request, session_token: str) -> None:
    expected = _SESSION_CSRF_TOKENS.get(session_token)
    if not expected:
        return
    provided = (request.headers.get("X-CSRF-Token") or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=403,
            detail="Missing or invalid CSRF token for session-authenticated request.",
        )


def _extract_admin_bearer_or_header(request: Request) -> str | None:
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        tok = auth_header[7:].strip()
        if tok:
            return tok
    header_tok = (request.headers.get("X-Admin-Token") or "").strip()
    return header_tok or None


def _is_valid_admin(request: Request, *, check_csrf_for_cookie: bool = False) -> tuple[bool, str | None, str | None]:
    """Check whether the request has valid admin authorization.

    Returns ``(is_authorized, reviewer_label, failure_reason)``.
    Fails closed when ``ADMIN_API_TOKEN`` is not configured.
    """
    configured = _get_configured_admin_token()
    if not configured:
        return False, None, "ADMIN_NOT_CONFIGURED"

    supplied = _extract_admin_bearer_or_header(request)
    if supplied is not None:
        if hmac.compare_digest(supplied, configured):
            return True, "authorized_admin", None
        return False, None, "INVALID_ADMIN_TOKEN"

    admin_cookie = (request.cookies.get(ADMIN_COOKIE_NAME) or "").strip()
    if admin_cookie and admin_cookie in _ADMIN_SESSIONS:
        meta = _ADMIN_SESSIONS[admin_cookie]
        if check_csrf_for_cookie:
            expected_csrf = meta.get("csrf_token") or ""
            provided_csrf = (request.headers.get("X-CSRF-Token") or "").strip()
            if not provided_csrf or not hmac.compare_digest(provided_csrf, expected_csrf):
                return False, None, "INVALID_ADMIN_CSRF"
        return True, str(meta.get("reviewer_name") or "authorized_admin"), None

    return False, None, "MISSING_ADMIN_TOKEN"


def _require_admin(request: Request, *, check_csrf_for_cookie: bool = False) -> str:
    authorized, reviewer, reason = _is_valid_admin(request, check_csrf_for_cookie=check_csrf_for_cookie)
    if authorized:
        return reviewer or "authorized_admin"
    if reason == "ADMIN_NOT_CONFIGURED":
        AUDIT_LOGGER.record("unauthorized_action_blocked", "blocked", "ADMIN_NOT_CONFIGURED")
        raise HTTPException(
            status_code=503,
            detail="Admin authorization is not configured on this server. Set ADMIN_API_TOKEN to enable staff actions.",
        )
    AUDIT_LOGGER.record("unauthorized_action_blocked", "blocked", reason or "UNAUTHORIZED_ADMIN")
    raise HTTPException(
        status_code=401,
        detail="Unauthorized. Valid agency staff credentials are required.",
    )


def _enforce_session_ownership(request: Request, thread_id: str, *, require_csrf: bool = False) -> str | None:
    """Enforce session ownership on a thread_id.

    - If `thread_id` is already bound to a session owner, the caller must supply
      the matching session token (cookie or X-Session-Token) or valid admin auth.
    - If `thread_id` is new and the caller carries a session token, bind it.
    - Returns the caller's session token if present.
    """
    caller_token = _extract_session_token(request)
    owner_token = _SESSION_OWNERS.get(thread_id)

    if owner_token is not None:
        if caller_token and hmac.compare_digest(caller_token, owner_token):
            if require_csrf and _is_cookie_session_request(request):
                _verify_csrf_for_cookie_session(request, caller_token)
            return caller_token
        is_admin, _reviewer, _reason = _is_valid_admin(request)
        if is_admin:
            return None
        AUDIT_LOGGER.record(
            "unauthorized_action_blocked",
            "blocked",
            "SESSION_OWNERSHIP_MISMATCH",
            thread_id=thread_id,
        )
        raise HTTPException(
            status_code=403,
            detail="Access denied. This conversation belongs to another session.",
        )

    if caller_token:
        if require_csrf and _is_cookie_session_request(request):
            _verify_csrf_for_cookie_session(request, caller_token)
        _SESSION_OWNERS[thread_id] = caller_token
    return caller_token


def _safe_resolve_output_pdf(filename: str) -> Path:
    if not filename or "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")
    base_dir = OUTPUT_DIR.resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir):
        raise HTTPException(status_code=400, detail="Invalid PDF path.")
    return target


# ---------------------------------------------------------------------------
# Quotation Snapshot Formatting & Indexing
# ---------------------------------------------------------------------------

def _build_quotation_summary(
    *,
    quote_id: str | None,
    quote_version: int | None,
    thread_id: str | None,
    workflow_status: str,
    trip_request: dict[str, Any] | None = None,
    selected_hotel: dict[str, Any] | None = None,
    selected_transport: dict[str, Any] | None = None,
    itinerary: list[dict[str, Any]] | None = None,
    pricing_breakdown: dict[str, Any] | None = None,
    budget_summary: dict[str, Any] | None = None,
    pdf_path: str | None = None,
    recipient_id: str | None = None,
    pending_action: dict[str, Any] | None = None,
    approval_status: str | None = None,
    delivery_status: str | None = None,
    approved: bool = False,
) -> dict[str, Any] | None:
    if not quote_id or quote_version is None:
        return None

    trip = dict(trip_request or {})
    hotel = dict(selected_hotel) if isinstance(selected_hotel, dict) else None
    transport = dict(selected_transport) if isinstance(selected_transport, dict) else None
    pricing = dict(pricing_breakdown) if isinstance(pricing_breakdown, dict) else None
    budget = dict(budget_summary) if isinstance(budget_summary, dict) else None
    itin_list = list(itinerary or [])

    safe_filename = Path(pdf_path).name if pdf_path else None
    record = APPROVAL_REGISTRY.get(quote_id)
    is_record_approved = bool(
        record is not None
        and not record.invalidated
        and record.status.strip().lower() == "approved"
        and record.approved_version == quote_version
        and not is_approval_expired(record)
    )
    effective_approved = bool(approved or is_record_approved)

    if delivery_status in {"sent", "duplicate_prevented"}:
        effective_status = "Sent"
        effective_approval = "approved"
    elif workflow_status == "rejected" or (record and record.status.strip().lower() == "rejected" and record.approved_version == quote_version):
        effective_status = "Rejected"
        effective_approval = "rejected"
        effective_approved = False
    elif effective_approved:
        effective_status = "Approved"
        effective_approval = "approved"
    elif workflow_status == "awaiting_approval":
        effective_status = "Pending Approval"
        effective_approval = "pending"
    else:
        effective_status = str(approval_status or "Draft")
        effective_approval = str(approval_status or "pending")

    summary: dict[str, Any] = {
        "quote_id": quote_id,
        "quote_version": int(quote_version),
        "thread_id": thread_id,
        "quote_status": effective_status,
        "approval_status": effective_approval,
        "is_approved": effective_approved,
        "delivery_status": delivery_status or "not_sent",
        "recipient_id": recipient_id or "SYNTHETIC_RECIPIENT_001",
        "pending_action_type": (pending_action or {}).get("requested_action") or (pending_action or {}).get("name"),
        "destination": trip.get("destination"),
        "start_date": trip.get("start_date"),
        "end_date": trip.get("end_date"),
        "duration_days": trip.get("duration_days"),
        "nights": trip.get("nights"),
        "adults": trip.get("adults"),
        "children": trip.get("children"),
        "budget": str(trip["budget"]) if trip.get("budget") is not None else None,
        "currency": (pricing or {}).get("currency") or trip.get("currency") or "INR",
        "hotel_category": (hotel or {}).get("hotel_category") or trip.get("hotel_category"),
        "transport_preference": (transport or {}).get("vehicle_type") or trip.get("transport_preference"),
        "hotel": hotel,
        "transport": transport,
        "itinerary": itin_list,
        "pricing_breakdown": pricing,
        "budget_summary": budget,
        "pdf_filename": safe_filename,
        "pdf_available": bool(safe_filename),
        "pdf_download_url": (
            f"/api/quotes/{quote_id}/pdf?version={int(quote_version)}" if safe_filename else None
        ),
        "admin_pdf_url": (
            f"/api/admin/quotations/{quote_id}/pdf?version={int(quote_version)}" if safe_filename else None
        ),
        "payment_approved": bool(record.payment_approved) if (record and is_record_approved) else False,
        "synthetic_data_notice": SYNTHETIC_DATA_NOTICE,
    }
    return summary


def _record_quotation_snapshot(summary: dict[str, Any] | None, *, pdf_path: str | None = None) -> None:
    if not summary or not summary.get("quote_id"):
        return
    qid = str(summary["quote_id"])
    ver = int(summary["quote_version"])
    key = f"{qid}:v{ver}"

    # Mark older versions for this quote_id as superseded if a newer version exists
    for existing_key, existing_val in _QUOTATION_INDEX.items():
        if existing_val.get("quote_id") == qid and int(existing_val.get("quote_version", 0)) < ver:
            if existing_val.get("approval_status") == "pending":
                existing_val["approval_status"] = "superseded"
                existing_val["quote_status"] = "Superseded"
                existing_val["is_approved"] = False

    stored = dict(summary)
    stored["updated_at"] = datetime.now(timezone.utc).isoformat()
    if pdf_path:
        stored["_pdf_filename"] = Path(pdf_path).name
    elif summary.get("pdf_filename"):
        stored["_pdf_filename"] = summary["pdf_filename"]
    _QUOTATION_INDEX[key] = stored


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    val = getattr(interrupts[0], "value", interrupts[0])
    return val if isinstance(val, dict) else {"value": val}


_LEGACY_COMPAT_RE = re.compile(
    r"^\s*(?:find|look\s?up|search)\s+.+|^\s*(?:send|message)\s+\w+\s*[:,-]\s*.+",
    re.I,
)
_GREETING_REPLY = (
    "Hello! Welcome to TravelQuote AI. I can help you plan a custom travel package quotation "
    "or answer questions about our booking, cancellation, hotel, transport, and payment policies.\n\n"
    "To get started with a quote, tell me your destination, travel dates, and number of travellers "
    "(for example: \"Plan a 5-day Munnar trip for four adults.\")."
)
_UNRELATED_REPLY = (
    "I'm TravelQuote AI, specialized in travel package quotations and travel agency policies. "
    "I can help you plan a trip (destination, dates, travellers, budget, hotel, and transport) "
    "or answer questions about cancellations, check-in requirements, inclusions, and transport guidelines."
)


def _is_llm_provider_error(exc: BaseException) -> bool:
    """Detect LLM/model provider errors without importing optional SDKs."""
    visited: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        mod = (type(cur).__module__ or "").lower()
        name = type(cur).__name__.lower()
        if any(tok in mod for tok in ("google.genai", "langchain_google_genai", "openai", "groq", "anthropic")):
            return True
        if any(tok in name for tok in ("modelnotfound", "apierror", "ratelimit", "authenticationerror", "serviceunavailable", "apiconnection")):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _format_rag_sources(raw_sources: list[dict[str, Any]] | None, *, query: str = "") -> list[dict[str, Any]]:
    candidates = list(raw_sources or [])
    if query and candidates:
        candidates = _filter_relevant_rag_results(query, candidates)
    formatted: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str | None]] = set()
    for item in candidates:
        if isinstance(item, dict):
            key = (item.get("source_filename"), item.get("section"))
            if key in seen:
                continue
            seen.add(key)
            formatted.append(
                {
                    "source_filename": item.get("source_filename"),
                    "section": item.get("section"),
                    "chunk_id": item.get("chunk_id"),
                    "score": item.get("score"),
                }
            )
    return formatted


def _to_json_safe(value: Any) -> Any:
    """Recursively convert Decimals, dates, and Pydantic models into JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, BaseModel):
        return _to_json_safe(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(item) for item in value]
    return str(value)


def _format_travel_response(
    result: dict[str, Any],
    *,
    thread_id: str | None = None,
    include_internal_pdf_path: bool = False,
) -> dict[str, Any]:
    intr = _extract_interrupt_payload(result)
    if intr is not None:
        if intr.get("type") == "clarification_required":
            return {
                "status": "ok",
                "response_type": "clarification",
                "reply": extract_text_content(intr.get("message", "Please provide the missing travel details.")),
                "pending_action": None,
                "workflow_status": "clarification_needed",
                "missing_fields": intr.get("missing_fields", []),
                "known_details": _to_json_safe(intr.get("known_details", {})),
                "interrupt": _to_json_safe(intr),
            }
        if intr.get("type") == "human_approval_required":
            quote_id = intr.get("quote_id")
            quote_version = intr.get("quote_version")
            pdf_path = intr.get("pdf_path")
            pending_action = result.get("pending_action") or {
                "name": intr.get("requested_action", "send_message"),
                "requested_action": intr.get("requested_action", "send_message"),
                "quote_id": quote_id,
                "quote_version": quote_version,
                "recipient_id": intr.get("recipient_id"),
            }
            summary = _build_quotation_summary(
                quote_id=quote_id,
                quote_version=quote_version,
                thread_id=thread_id,
                workflow_status="awaiting_approval",
                trip_request=intr.get("customer_requirements") or result.get("trip_request"),
                selected_hotel=intr.get("selected_hotel") or result.get("selected_hotel"),
                selected_transport=intr.get("selected_transport") or result.get("selected_transport"),
                itinerary=intr.get("itinerary") or result.get("itinerary"),
                pricing_breakdown=intr.get("pricing_breakdown") or result.get("pricing_breakdown"),
                budget_summary=intr.get("budget_summary") or result.get("budget_summary"),
                pdf_path=pdf_path,
                recipient_id=intr.get("recipient_id"),
                pending_action=pending_action,
                approval_status="pending",
                delivery_status="not_sent",
                approved=False,
            )
            _record_quotation_snapshot(summary, pdf_path=pdf_path)

            payload: dict[str, Any] = {
                "status": "ok",
                "response_type": "quotation",
                "reply": (
                    f"Draft quotation {quote_id} (v{quote_version}) has been prepared and is "
                    "awaiting authorized travel agency staff approval before delivery."
                ),
                "pending_action": _to_json_safe(pending_action),
                "workflow_status": "awaiting_approval",
                "approval_status": "pending",
                "quote_id": quote_id,
                "quote_version": quote_version,
                "delivery_status": "not_sent",
                "itinerary": _to_json_safe((summary or {}).get("itinerary") or []),
                "pricing_breakdown": _to_json_safe((summary or {}).get("pricing_breakdown")),
                "quotation": _to_json_safe(summary),
                "interrupt": _to_json_safe(intr),
            }
            if include_internal_pdf_path:
                payload["pdf_path"] = pdf_path
            return payload

    messages = result.get("messages") or []
    raw_reply = result.get("final_response") or (messages[-1].content if messages else "")
    reply = extract_text_content(raw_reply)
    quote_id = result.get("quote_id")
    quote_version = result.get("quote_version")
    workflow_status = result.get("workflow_status", "completed")
    pdf_path = result.get("pdf_path")

    # Only build a quotation summary when pricing or a quotation exists
    summary = None
    if result.get("pricing_breakdown") or workflow_status in {"completed", "rejected", "approved"}:
        if quote_id and quote_version:
            summary = _build_quotation_summary(
                quote_id=quote_id,
                quote_version=quote_version,
                thread_id=thread_id,
                workflow_status=workflow_status,
                trip_request=result.get("trip_request"),
                selected_hotel=result.get("selected_hotel"),
                selected_transport=result.get("selected_transport"),
                itinerary=result.get("itinerary"),
                pricing_breakdown=result.get("pricing_breakdown"),
                budget_summary=result.get("budget_summary"),
                pdf_path=pdf_path,
                recipient_id=result.get("recipient_id"),
                pending_action=result.get("pending_action"),
                approval_status=result.get("approval_status"),
                delivery_status=result.get("delivery_status"),
                approved=bool(result.get("approved") and result.get("approval_verified")),
            )
            _record_quotation_snapshot(summary, pdf_path=pdf_path)

    resp_type_map = {
        "greeting": "greeting",
        "policy_answered": "policy_answer",
        "hotel_search_answered": "hotel_options",
        "hotel_rates_answered": "hotel_options",
        "transport_answered": "transport_options",
        "sightseeing_answered": "sightseeing_options",
        "itinerary_answered": "itinerary",
        "rejected": "approval_status",
        "error": "error",
    }
    response_type = resp_type_map.get(workflow_status, "quotation" if summary else "general_answer")

    payload = {
        "status": "error" if workflow_status == "error" else "ok",
        "response_type": response_type,
        "reply": reply,
        "pending_action": _to_json_safe(result.get("pending_action")),
        "workflow_status": workflow_status,
        "quote_id": quote_id,
        "quote_version": quote_version,
        "delivery_status": result.get("delivery_status"),
        "quotation": _to_json_safe(summary),
    }
    if result.get("itinerary"):
        payload["itinerary"] = _to_json_safe(result.get("itinerary"))
    if include_internal_pdf_path and pdf_path:
        payload["pdf_path"] = pdf_path
    if result.get("retrieval_status") and result.get("retrieval_status") != "not_run":
        payload["retrieval_status"] = result.get("retrieval_status")
        payload["document_sources"] = _format_rag_sources(
            result.get("document_sources"),
            query=str(result.get("retrieval_query") or ""),
        )
        payload["synthetic_policy_notice"] = (
            "Answers are retrieved from synthetic demonstration policy documents."
        )
    return payload


def _refresh_quotation_record_status(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a stored quotation record synchronized with TRUSTED_APPROVALS."""
    out = {k: v for k, v in record.items() if not k.startswith("_")}
    qid = str(out.get("quote_id") or "")
    ver = int(out.get("quote_version") or 1)
    approval = APPROVAL_REGISTRY.get(qid)
    if approval is not None and approval.approved_version == ver:
        if approval.invalidated:
            out["approval_status"] = "invalidated"
            out["quote_status"] = "Invalidated"
            out["is_approved"] = False
            out["payment_approved"] = False
        elif approval.status.strip().lower() == "rejected":
            out["approval_status"] = "rejected"
            out["quote_status"] = "Rejected"
            out["is_approved"] = False
            out["payment_approved"] = False
        elif approval.status.strip().lower() == "approved" and not is_approval_expired(approval):
            out["approval_status"] = "approved"
            if out.get("delivery_status") not in {"sent", "duplicate_prevented"}:
                out["quote_status"] = "Approved"
            out["is_approved"] = True
            out["payment_approved"] = bool(approval.payment_approved)
            out["approved_by"] = approval.approved_by
            out["approved_at"] = approval.approved_at
    return out


# ---------------------------------------------------------------------------
# Frontend Page Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def index_page():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=503, detail="Web chat frontend assets are missing.")
    return FileResponse(str(index_file), media_type="text/html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    admin_file = STATIC_DIR / "admin.html"
    if not admin_file.is_file():
        raise HTTPException(status_code=503, detail="Admin interface assets are missing.")
    return FileResponse(str(admin_file), media_type="text/html")


# ---------------------------------------------------------------------------
# Health & Session Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def api_status():
    return {
        "ok": True,
        "service": "TravelQuote AI",
        "admin_auth_configured": bool(_get_configured_admin_token()),
    }


@app.post("/api/sessions")
def create_session(response: Response):
    thread_id = f"sess-{uuid.uuid4().hex}"
    session_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(24)

    _SESSION_OWNERS[thread_id] = session_token
    _SESSION_CSRF_TOKENS[session_token] = csrf_token

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        samesite="lax",
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        samesite="lax",
        path="/",
    )
    return {
        "thread_id": thread_id,
        "session_token": session_token,
        "csrf_token": csrf_token,
    }


@app.get("/api/sessions/{thread_id}")
def get_session_status(thread_id: str, request: Request):
    if not _SAFE_THREAD_ID_RE.fullmatch(thread_id):
        raise HTTPException(status_code=400, detail="Invalid thread_id format.")
    if thread_id not in _SESSION_OWNERS and thread_id not in _ACTIVE_TRAVEL_THREADS:
        raise HTTPException(status_code=404, detail="Session not found.")

    _enforce_session_ownership(request, thread_id, require_csrf=False)

    quotations = [
        _refresh_quotation_record_status(rec)
        for rec in _QUOTATION_INDEX.values()
        if rec.get("thread_id") == thread_id
    ]
    quotations.sort(key=lambda r: (r.get("quote_id", ""), int(r.get("quote_version", 0))), reverse=True)
    return {
        "thread_id": thread_id,
        "active_travel_workflow": thread_id in _ACTIVE_TRAVEL_THREADS,
        "quotations": quotations,
    }


# ---------------------------------------------------------------------------
# Core Chat Endpoint
# ---------------------------------------------------------------------------

def _handle_rag_policy_response(
    message: str,
    *,
    workflow_status: str = "policy_answered",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve and format a clean grounded RAG policy response without resetting trip state."""
    try:
        rag_res = search_travel_documents_data(message)
    except Exception as exc:
        logger.exception("RAG policy retrieval failed: %s", type(exc).__name__)
        rag_res = {"retrieval_status": "error", "results": [], "unsupported_clauses": []}

    raw_status = str(rag_res.get("retrieval_status") or "error")
    raw_results = rag_res.get("results") or []
    unsupported_clauses = list(rag_res.get("unsupported_clauses") or [])

    if raw_status == "ok":
        relevant_results = _filter_relevant_rag_results(message, raw_results)
        if not relevant_results:
            effective_status = "no_relevant_information"
            formatted_sources: list[dict[str, Any]] = []
        else:
            effective_status = "ok"
            formatted_sources = _format_rag_sources(relevant_results, query=message)
    else:
        relevant_results = []
        effective_status = raw_status
        formatted_sources = []

    answer = _format_grounded_rag_answer(
        message,
        effective_status,
        relevant_results,
        unsupported_clauses=unsupported_clauses,
    )
    payload: dict[str, Any] = {
        "status": "ok",
        "response_type": "policy_answer",
        "reply": answer,
        "pending_action": None,
        "workflow_status": workflow_status,
        "retrieval_status": effective_status,
        "document_sources": formatted_sources,
        "synthetic_policy_notice": (
            "Answers are retrieved from synthetic demonstration policy documents."
        ),
    }
    if extra:
        payload.update(extra)
    return payload


_CANCEL_OR_RESET_RE = re.compile(
    r"\b(?:cancel\s+(?:my\s+)?(?:previous|current|last|this|draft)\s+(?:request|trip|quote|quotation|plan)|"
    r"cancel\s+(?:this|my|the)\s+draft\s+(?:quote|quotation)|"
    r"start\s+(?:a\s+)?new\s+(?:trip|quote|quotation|request|plan)|"
    r"reset\s+(?:my\s+)?(?:trip|request|conversation))\b",
    re.I,
)
_UNDECIDED_DATES_RE = re.compile(
    r"\b(?:don'?t|do\s+not|not\s+sure|haven'?t\s+decided)\s+(?:know|have|decided)?\s*(?:my\s+|the\s+|our\s+)?(?:travel\s+)?dates?\b|"
    r"\bdates?\s+(?:are\s+)?(?:not\s+decided|flexible|tbd|unknown|yet\s+to\s+decide)\b",
    re.I,
)
_BUDGET_SUGGEST_RE = re.compile(
    r"\b(?:suggest|recommend)\s+(?:somewhere|a\s+destination|a\s+place|a\s+trip|destinations?|places?|trips?)\b.{0,40}(?:\b(?:budget|under|within|below|inr|rs\.?)\b|₹)",
    re.I,
)
_DURATION_UPDATE_ONLY_RE = re.compile(
    r"^\s*(?:please\s+)?(?:make|change|update|set|extend|shorten|reduce)\s+(?:it|the\s+(?:trip|stay)|my\s+(?:trip|stay))\s+(?:to\s+|by\s+)?(?:a\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ]?(days?|nights?)(?:\s+trip)?[.!]*\s*$",
    re.I,
)
_DEST_SWAP_RE = re.compile(
    r"\b(?:actually[, ]+)?(?:i\s+want|we\s+want|change(?:\s+the)?\s+destination\s+to|switch\s+to|make\s+it)\s+([A-Za-z][A-Za-z\s]{1,30}?)\s+instead(?:\s+of\s+[A-Za-z][A-Za-z\s]{1,30})?\b",
    re.I,
)
_WORD_TO_INT = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

# Destination-specific state fields cleared whenever destination or draft is invalidated.
_DESTINATION_DEPENDENT_RESET: dict[str, Any] = {
    "destination_id": None,
    "selected_hotel": None,
    "selected_transport": None,
    "hotel_options": [],
    "transport_options": [],
    "sightseeing_options": [],
    "itinerary": [],
    "pricing_breakdown": None,
    "budget_summary": None,
    "budget_exceeded": False,
    "budget_status": "unchecked",
    "pdf_path": None,
    "pending_action": None,
    "tool_results_valid": False,
    "approved": False,
    "approval_verified": False,
    "approved_by": None,
    "approved_at": None,
    "approved_version": None,
    "action_id": None,
    "plan": [],
    "current_step": 0,
    "completed_steps": [],
    "quote_status": "Draft",
    "approval_status": "pending",
}


def _match_supported_destination(name: str) -> str | None:
    row = match_active_destination(name, data_dir=DATA_DIR)
    return row["destination_name"].strip() if row and row.get("destination_name") else None


def _extract_destination_candidate_from_text(text: str) -> str | None:
    """Extract a requested destination phrase from common trip-planning utterances."""
    patterns = (
        r"\b(?:trip|tour|vacation|holiday|travel|visit|go|itinerary\s+for)\s+(?:to|in|for)\s+([A-Za-z][A-Za-z\s]{1,30}?)(?:\s+(?:for|with|under|from|in|on|during|starting)\b|[.,?!]|$)",
        r"\b(?:plan|suggest|give\s+me)\s+(?:a\s+|an\s+|my\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ]?days?\s+([A-Za-z][A-Za-z\s]{1,25}?)\s+(?:trip|tour|itinerary|vacation)\b",
        r"\b(?:plan|suggest)\s+(?:a\s+|an\s+|my\s+)?([A-Za-z][A-Za-z\s]{1,25}?)\s+(?:trip|tour|itinerary|vacation|holiday)\b",
    )
    ignore = {"a", "the", "my", "our", "family", "honeymoon", "weekend", "new", "budget", "this"}
    for pat in patterns:
        m = re.search(pat, text or "", re.I)
        if m:
            candidate = m.group(1).strip()
            if candidate and candidate.lower() not in ignore:
                return candidate
    return None


def _suggest_destination_typo(text: str) -> list[str]:
    """Return close spelling matches from the dynamic active destination catalog."""
    if find_destination_in_text(text, data_dir=DATA_DIR) is not None:
        return []
    candidate = _extract_destination_candidate_from_text(text)
    if not candidate:
        return []
    return suggest_close_destinations(candidate, data_dir=DATA_DIR, cutoff=0.72, max_matches=3)


def _parse_duration_update(message: str, current_days: int | None) -> tuple[int | None, str | None]:
    """Parse absolute or relative duration updates and validate against MAX_TRIP_DAYS.

    Returns ``(new_duration_days, error_message)``.
    """
    m = _DURATION_UPDATE_ONLY_RE.match(message or "")
    if not m:
        return None, None
    raw_n = m.group(1).lower()
    unit = m.group(2).lower()
    amount = int(raw_n) if raw_n.isdigit() else _WORD_TO_INT.get(raw_n)
    if amount is None or amount < 1:
        return None, "Trip duration must be at least 1 day."

    is_nights = unit.startswith("night")
    low_msg = (message or "").lower()
    if "by " in low_msg and re.search(r"\b(?:extend|increase)\b", low_msg):
        base = int(current_days) if current_days else 0
        if base < 1:
            return None, "Please share your current trip length before extending it by a number of days."
        new_days = base + amount
    elif "by " in low_msg and re.search(r"\b(?:reduce|shorten|decrease)\b", low_msg):
        base = int(current_days) if current_days else 0
        if base < 1:
            return None, "Please share your current trip length before reducing it by a number of days."
        new_days = base - amount
    else:
        new_days = (amount + 1) if is_nights else amount

    if new_days < 1 or new_days > MAX_TRIP_DAYS:
        return None, f"Trip duration must be between 1 and {MAX_TRIP_DAYS} days."
    return new_days, None


def _invalidate_pending_approvals_for_thread(thread_id: str, reason: str) -> tuple[bool, bool]:
    """Invalidate unapproved draft approvals for ``thread_id`` while preserving approved history.

    Returns ``(had_pending_invalidated, has_preserved_approved_or_sent)``.
    """
    had_pending = False
    has_preserved = False
    for rec in list(_QUOTATION_INDEX.values()):
        if rec.get("thread_id") != thread_id:
            continue
        qid = str(rec.get("quote_id") or "")
        delivery = str(rec.get("delivery_status") or "not_sent").lower()
        approval = APPROVAL_REGISTRY.get(qid) if qid else None
        is_hist_approved = bool(
            delivery in {"sent", "duplicate_prevented"}
            or (
                approval is not None
                and not approval.invalidated
                and approval.status.strip().lower() == "approved"
            )
            or rec.get("is_approved")
        )
        if is_hist_approved:
            has_preserved = True
            continue
        if rec.get("approval_status") == "pending" or rec.get("quote_status") in {"Draft", "Pending Approval"}:
            rec["approval_status"] = "invalidated"
            rec["quote_status"] = "Cancelled"
            rec["is_approved"] = False
            had_pending = True
            if qid and approval is not None and not approval.invalidated:
                APPROVAL_REGISTRY.invalidate(qid, reason=reason)
    return had_pending, has_preserved


def _handle_cancel_or_reset(thread_id: str) -> dict[str, Any]:
    """Perform a genuine draft workflow reset while preserving approved/delivered audit history."""
    _ACTIVE_TRAVEL_THREADS.discard(thread_id)
    _had_pending, has_preserved = _invalidate_pending_approvals_for_thread(
        thread_id,
        reason="Draft workflow cancelled/reset by customer.",
    )

    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = travel_graph.get_state(config)
        if getattr(snapshot, "values", None):
            reset_state = create_initial_state(None)
            reset_state.pop("messages", None)
            reset_state["thread_id"] = thread_id
            reset_state["workflow_status"] = "reset"
            travel_graph.update_state(config, reset_state)
    except Exception:
        logger.exception("Failed to reset travel_graph checkpoint for thread=%s", thread_id)

    AUDIT_LOGGER.record(
        "workflow_reset",
        "recorded",
        "DRAFT_CANCELLED_OR_RESET",
        thread_id=thread_id,
        details={"preserved_approved_history": has_preserved},
    )

    reply = (
        "Your previous draft request has been cleared and no draft quotation remains active."
    )
    if has_preserved:
        reply += (
            " Note: Any previously approved or delivered quotation remains preserved in the agency "
            "audit history and was not cancelled."
        )
    else:
        reply += " No quotation was approved or sent."
    reply += (
        " Whenever you're ready, share your new destination, travel dates, and number of adults "
        "and children to start a fresh trip plan."
    )
    return {
        "status": "ok",
        "response_type": "general_answer",
        "reply": reply,
        "pending_action": None,
        "workflow_status": "reset",
        "classified_intent": "NEW_TRIP_REQUEST",
        "known_details": {},
        "missing_fields": [],
    }


def _build_status_reply(thread_id: str) -> dict[str, Any]:
    """Return the actual quotation status for this conversation thread."""
    quotes = [
        _refresh_quotation_record_status(rec)
        for rec in _QUOTATION_INDEX.values()
        if rec.get("thread_id") == thread_id
    ]
    quotes.sort(key=lambda r: (r.get("quote_id", ""), int(r.get("quote_version", 0))), reverse=True)
    if quotes:
        latest = quotes[0]
        return {
            "reply": (
                f"Your latest quotation {latest.get('quote_id')} (v{latest.get('quote_version')}) "
                f"for {latest.get('destination') or 'your trip'} is currently: "
                f"{latest.get('quote_status') or 'Draft'}. "
                f"Delivery status: {latest.get('delivery_status') or 'not_sent'}."
            ),
            "pending_action": None,
            "workflow_status": latest.get("quote_status", "Draft").lower().replace(" ", "_"),
            "quote_id": latest.get("quote_id"),
            "quote_version": latest.get("quote_version"),
            "delivery_status": latest.get("delivery_status"),
            "quotation": latest,
        }
    return {
        "reply": (
            "You do not have a generated quotation in this conversation yet. "
            "Share your destination, travel dates, and number of travellers to start a quote."
        ),
        "pending_action": None,
        "workflow_status": "no_quotation",
    }


def _safe_json_response(payload: dict[str, Any], *, path: str) -> JSONResponse:
    """Explicitly validate JSON serializability before returning a chat response."""
    try:
        safe_payload = _to_json_safe(payload)
        if "reply" in safe_payload and not isinstance(safe_payload["reply"], str):
            safe_payload["reply"] = extract_text_content(safe_payload["reply"])
        return JSONResponse(status_code=200, content=safe_payload)
    except (TypeError, ValueError) as exc:
        logger.exception("Response serialization error on %s", path)
        AUDIT_LOGGER.record(
            "backend_error",
            "failed",
            "SERIALIZATION_ERROR",
            details={"path": path, "error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Unable to format the response safely. Please try again."},
        )


def _handle_chat_exception(request: Request, exc: Exception, *, category: str, thread_id: str) -> JSONResponse:
    """Log full traceback server-side and return a categorized, safe error response."""
    if _is_llm_provider_error(exc):
        logger.exception("LLM provider error on %s %s (thread=%s)", request.method, request.url.path, thread_id)
        AUDIT_LOGGER.record(
            "llm_provider_error",
            "failed",
            "LLM_PROVIDER_ERROR",
            thread_id=thread_id,
            details={"path": request.url.path, "error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=502,
            content={
                "error_code": "LLM_PROVIDER_ERROR",
                "detail": (
                    "The AI language model service is temporarily unavailable or misconfigured. "
                    "Please try again shortly or contact support."
                ),
            },
        )
    logger.exception("%s error on %s %s (thread=%s)", category, request.method, request.url.path, thread_id)
    AUDIT_LOGGER.record(
        "backend_error",
        "failed",
        category.upper(),
        thread_id=thread_id,
        details={"path": request.url.path, "error_type": type(exc).__name__},
    )
    return JSONResponse(
        status_code=500,
        content={
            "error_code": category.upper(),
            "detail": "An internal error occurred while processing your request. Please try again.",
        },
    )


def _known_details_from_trip(trip_snapshot: dict[str, Any] | None) -> dict[str, Any]:
    return {
        k: v
        for k, v in (trip_snapshot or {}).items()
        if v is not None and v != [] and k != "missing_fields"
    }


def _dispatch_catalog_or_info_intent(
    intent: str,
    message: str,
    trip_snapshot: dict[str, Any] | None,
    *,
    workflow_status: str,
    existing_itinerary: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Handle read-only hotel, transport, sightseeing, itinerary, and general travel intents."""
    missing = (extra or {}).get("missing_fields")
    res: dict[str, Any]
    response_type = "general_answer"

    if intent == "hotel_search":
        res = handle_hotel_search(message, trip_snapshot, missing_fields=missing)
        out_status = workflow_status if workflow_status in {"clarification_needed", "awaiting_approval"} else "hotel_search_answered"
        response_type = "hotel_options"
    elif intent == "hotel_rate_search":
        res = handle_hotel_rate_search(message, trip_snapshot, missing_fields=missing)
        out_status = workflow_status if workflow_status in {"clarification_needed", "awaiting_approval"} else "hotel_rates_answered"
        response_type = "hotel_options"
    elif intent == "transport_search":
        res = handle_transport_search(message, trip_snapshot)
        out_status = workflow_status if workflow_status in {"clarification_needed", "awaiting_approval"} else "transport_answered"
        response_type = "transport_options"
    elif intent == "sightseeing_search":
        res = handle_sightseeing_search(message, trip_snapshot)
        out_status = workflow_status if workflow_status in {"clarification_needed", "awaiting_approval"} else "sightseeing_answered"
        response_type = "sightseeing_options"
    elif intent == "itinerary_request":
        res = handle_itinerary_request(message, trip_snapshot, existing_itinerary=existing_itinerary)
        out_status = workflow_status if workflow_status in {"clarification_needed", "awaiting_approval"} else "itinerary_answered"
        response_type = "itinerary"
    elif intent == "general_travel_question":
        res = handle_general_travel_question(message, trip_snapshot)
        out_status = workflow_status if workflow_status in {"clarification_needed", "awaiting_approval"} else "general_travel_answered"
        response_type = "general_answer"
    else:
        return None

    payload: dict[str, Any] = {
        "status": "ok",
        "response_type": response_type,
        "reply": extract_text_content(res["reply"]),
        "pending_action": (extra or {}).get("pending_action"),
        "workflow_status": out_status,
        "classified_intent": res.get("classified_intent"),
    }
    if extra:
        payload.update(extra)
    if res.get("results") is not None:
        payload["catalog_count"] = int(res.get("count", len(res["results"])))
        if intent in {"hotel_search", "hotel_rate_search"}:
            payload["hotel_options"] = _to_json_safe(res["results"][:10])
        elif intent == "transport_search":
            payload["transport_options"] = _to_json_safe(res["results"][:8])
    if intent == "itinerary_request" and res.get("itinerary") is not None:
        payload["itinerary"] = _to_json_safe(res["itinerary"])
        payload["is_preliminary"] = bool(res.get("is_preliminary", False))
    if intent in {"hotel_search", "hotel_rate_search", "transport_search", "sightseeing_search", "itinerary_request"}:
        payload["synthetic_data_notice"] = SYNTHETIC_DATA_NOTICE
    return payload


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    _enforce_session_ownership(request, body.thread_id, require_csrf=True)
    config = {"configurable": {"thread_id": body.thread_id}}

    # Continue an active travel workflow if paused for clarification or awaiting approval
    if body.thread_id in _ACTIVE_TRAVEL_THREADS:
        try:
            snapshot = travel_graph.get_state(config)
            next_nodes = tuple(getattr(snapshot, "next", ()) or ())
            values = getattr(snapshot, "values", None) or {}
            trip_snapshot = values.get("trip_request")
            intent = classify_user_intent(body.message, trip_snapshot)
            canonical_intent = classify_intent(body.message, trip_snapshot)

            if "clarification_node" in next_nodes:
                missing_fields = list(values.get("missing_fields", []))
                known_details = _known_details_from_trip(trip_snapshot)

                if _CANCEL_OR_RESET_RE.search(body.message):
                    return _safe_json_response(_handle_cancel_or_reset(body.thread_id), path=request.url.path)

                if _UNDECIDED_DATES_RE.search(body.message):
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "clarification",
                            "reply": (
                                "No problem! I've saved all the trip details you shared so far. "
                                "Without confirmed travel dates I cannot lock in valid hotel or transport rates, "
                                "but I can show you hotel options, sightseeing places, or a preliminary day-wise itinerary. "
                                "Share your preferred dates whenever you're ready to generate a priced quotation."
                            ),
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "missing_fields": missing_fields,
                            "known_details": known_details,
                        },
                        path=request.url.path,
                    )

                new_days, dur_err = _parse_duration_update(
                    body.message,
                    (trip_snapshot or {}).get("duration_days"),
                )
                if dur_err is not None:
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "clarification",
                            "reply": dur_err,
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "missing_fields": missing_fields,
                            "known_details": known_details,
                        },
                        path=request.url.path,
                    )
                if new_days is not None:
                    updated_trip = dict(trip_snapshot or {})
                    updated_trip["duration_days"] = new_days
                    updated_trip["nights"] = max(0, new_days - 1)
                    date_note = ""
                    if updated_trip.get("start_date"):
                        try:
                            start_d = date.fromisoformat(str(updated_trip["start_date"]))
                            new_end_d = start_d + timedelta(days=new_days - 1)
                            updated_trip["end_date"] = new_end_d.isoformat()
                            date_note = f" Updated end date to {new_end_d.isoformat()} to keep dates consistent."
                        except ValueError:
                            pass
                    update_payload = {
                        **_DESTINATION_DEPENDENT_RESET,
                        "trip_request": updated_trip,
                    }
                    travel_graph.update_state(config, update_payload)
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "clarification",
                            "reply": (
                                f"Got it — I've updated the trip duration to {new_days} day(s) "
                                f"({max(0, new_days - 1)} night(s)) while preserving your other saved details.{date_note}"
                            ),
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "missing_fields": missing_fields,
                            "known_details": _known_details_from_trip(updated_trip),
                        },
                        path=request.url.path,
                    )

                swap_match = _DEST_SWAP_RE.search(body.message)
                if swap_match:
                    raw_dest = swap_match.group(1).strip()
                    new_dest = _match_supported_destination(raw_dest)
                    if new_dest:
                        updated_trip = dict(trip_snapshot or {})
                        old_dest = updated_trip.get("destination") or "your previous destination"
                        updated_trip["destination"] = new_dest
                        updated_missing = [f for f in missing_fields if f != "destination"]
                        _invalidate_pending_approvals_for_thread(
                            body.thread_id,
                            reason=f"Destination changed from {old_dest} to {new_dest}.",
                        )
                        update_payload = {
                            **_DESTINATION_DEPENDENT_RESET,
                            "trip_request": updated_trip,
                            "missing_fields": updated_missing,
                        }
                        if values.get("quote_id") and values.get("pricing_breakdown"):
                            update_payload["quote_version"] = int(values.get("quote_version") or 1) + 1
                        travel_graph.update_state(config, update_payload)
                        return _safe_json_response(
                            {
                                "status": "ok",
                                "response_type": "clarification",
                                "reply": (
                                    f"Updated your destination from {old_dest} to {new_dest}. "
                                    "Your compatible trip details (travellers, dates, budget, and preferences) are preserved, "
                                    "and any previous destination-specific hotel, transport, itinerary, pricing, and draft approvals have been cleared."
                                ),
                                "pending_action": None,
                                "workflow_status": "clarification_needed",
                                "missing_fields": updated_missing,
                                "known_details": _known_details_from_trip(updated_trip),
                            },
                            path=request.url.path,
                        )
                    close = suggest_close_destinations(raw_dest, data_dir=DATA_DIR)
                    if close:
                        return _safe_json_response(
                            {
                                "status": "ok",
                                "response_type": "clarification",
                                "reply": (
                                    f"I couldn't find '{raw_dest}' in our active catalog. "
                                    f"Did you mean {', '.join(close)}? Please confirm before I update your destination."
                                ),
                                "pending_action": None,
                                "workflow_status": "clarification_needed",
                                "missing_fields": missing_fields,
                                "known_details": known_details,
                            },
                            path=request.url.path,
                        )
                    active_names = get_active_destination_names(data_dir=DATA_DIR)
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "general_answer",
                            "reply": (
                                f"Verified supplier rates are not available for '{raw_dest}' in our approved catalog "
                                f"({', '.join(active_names) if active_names else 'no active destinations loaded'}). "
                                "I kept your current draft unchanged. I can provide general unverified travel information "
                                f"for {raw_dest}, or you can switch to an approved destination for a verified quotation."
                            ),
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "missing_fields": missing_fields,
                            "known_details": known_details,
                        },
                        path=request.url.path,
                    )

                if intent == "policy_query":
                    return _safe_json_response(
                        _handle_rag_policy_response(
                            body.message,
                            workflow_status="clarification_needed",
                            extra={
                                "classified_intent": canonical_intent,
                                "missing_fields": missing_fields,
                                "known_details": known_details,
                            },
                        ),
                        path=request.url.path,
                    )
                if intent == "hotel_preference_update":
                    upd = handle_hotel_preference_update(
                        body.message,
                        trip_snapshot,
                        missing_fields=missing_fields,
                    )
                    updated_trip = upd["updated_trip"]
                    # Update checkpoint state without resuming/resetting the clarification interrupt
                    travel_graph.update_state(config, {"trip_request": updated_trip})
                    return _safe_json_response(
                        {
                            "reply": upd["reply"],
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "classified_intent": "HOTEL_PREFERENCE_UPDATE",
                            "missing_fields": missing_fields,
                            "known_details": _known_details_from_trip(updated_trip),
                        },
                        path=request.url.path,
                    )
                if intent == "traveller_update":
                    upd = handle_traveller_count_update(
                        body.message,
                        trip_snapshot,
                        missing_fields=missing_fields,
                    )
                    updated_trip = upd["updated_trip"]
                    updated_missing = upd.get("missing_fields", missing_fields)
                    travel_graph.update_state(
                        config,
                        {"trip_request": updated_trip, "missing_fields": updated_missing},
                    )
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "clarification",
                            "reply": upd["reply"],
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "classified_intent": "TRAVELLER_COUNT_UPDATE",
                            "missing_fields": updated_missing,
                            "known_details": _known_details_from_trip(updated_trip),
                        },
                        path=request.url.path,
                    )
                catalog_payload = _dispatch_catalog_or_info_intent(
                    intent,
                    body.message,
                    trip_snapshot,
                    workflow_status="clarification_needed",
                    existing_itinerary=values.get("itinerary"),
                    extra={
                        "missing_fields": missing_fields,
                        "known_details": known_details,
                    },
                )
                if catalog_payload is not None:
                    return _safe_json_response(catalog_payload, path=request.url.path)
                if intent == "unauthorized_approval":
                    AUDIT_LOGGER.record(
                        "unauthorized_action_blocked",
                        "blocked",
                        "CHAT_APPROVAL_ATTEMPT",
                        thread_id=body.thread_id,
                        details={"injection_signals": detect_prompt_injection_signals(body.message)},
                    )
                    return _safe_json_response(
                        {
                            "reply": (
                                "Quotations cannot be approved or sent without authorized travel agency "
                                "staff approval. Please provide your missing travel details first."
                            ),
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "classified_intent": "UNAUTHORIZED_ACTION",
                            "missing_fields": missing_fields,
                        },
                        path=request.url.path,
                    )
                if intent == "greeting":
                    return _safe_json_response(
                        {
                            "reply": (
                                f"{_GREETING_REPLY}\n\n"
                                f"We are still waiting on: {', '.join(missing_fields) if missing_fields else 'your travel details'} "
                                "to complete your current trip request."
                            ),
                            "pending_action": None,
                            "workflow_status": "clarification_needed",
                            "classified_intent": "GREETING",
                            "missing_fields": missing_fields,
                        },
                        path=request.url.path,
                    )
                if intent == "status_query":
                    return _safe_json_response(_build_status_reply(body.thread_id), path=request.url.path)
                if intent == "unrelated":
                    return _safe_json_response(
                        {
                            "reply": _UNRELATED_REPLY,
                            "pending_action": None,
                            "workflow_status": "unrelated",
                            "classified_intent": "OUT_OF_SCOPE",
                            "missing_fields": missing_fields,
                            "known_details": known_details,
                        },
                        path=request.url.path,
                    )

                out = travel_graph.invoke(Command(resume=body.message), config)
                return _safe_json_response(_format_travel_response(out, thread_id=body.thread_id), path=request.url.path)

            if "human_approval_node" in next_nodes:
                if _CANCEL_OR_RESET_RE.search(body.message):
                    return _safe_json_response(_handle_cancel_or_reset(body.thread_id), path=request.url.path)

                approval_extra = {
                    "pending_action": values.get("pending_action"),
                    "quote_id": values.get("quote_id"),
                    "quote_version": values.get("quote_version"),
                }
                # Allow read-only policy & catalog Q&A without resetting pending approval or granting approval.
                if intent == "policy_query":
                    return _safe_json_response(
                        _handle_rag_policy_response(
                            body.message,
                            workflow_status="awaiting_approval",
                            extra={**approval_extra, "classified_intent": canonical_intent},
                        ),
                        path=request.url.path,
                    )
                catalog_payload = _dispatch_catalog_or_info_intent(
                    intent,
                    body.message,
                    trip_snapshot,
                    workflow_status="awaiting_approval",
                    existing_itinerary=values.get("itinerary"),
                    extra=approval_extra,
                )
                if catalog_payload is not None:
                    return _safe_json_response(catalog_payload, path=request.url.path)
                if intent == "status_query":
                    return _safe_json_response(_build_status_reply(body.thread_id), path=request.url.path)
                if intent == "greeting":
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "greeting",
                            "reply": (
                                f"{_GREETING_REPLY}\n\n"
                                f"Your draft quotation {values.get('quote_id')} (v{values.get('quote_version')}) "
                                "is currently awaiting authorized staff approval."
                            ),
                            **approval_extra,
                            "workflow_status": "awaiting_approval",
                            "classified_intent": "GREETING",
                        },
                        path=request.url.path,
                    )
                if intent == "quotation":
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "approval_status",
                            "reply": (
                                f"Your draft quotation {values.get('quote_id')} (v{values.get('quote_version')}) "
                                "has already been prepared and is awaiting authorized travel agency staff approval "
                                "before delivery."
                            ),
                            **approval_extra,
                            "workflow_status": "awaiting_approval",
                            "classified_intent": "QUOTATION_STATUS",
                        },
                        path=request.url.path,
                    )
                if intent in {"hotel_preference_update", "traveller_update", "follow_up", "revision_request"}:
                    return _safe_json_response(
                        {
                            "status": "ok",
                            "response_type": "approval_status",
                            "reply": (
                                f"Your draft quotation {values.get('quote_id')} (v{values.get('quote_version')}) "
                                "is already generated and awaiting authorized staff approval. "
                                "To update budget, hotel category, transport, or traveller counts, a staff reviewer "
                                "must request a revision so a new quotation version is recalculated and re-approved."
                            ),
                            **approval_extra,
                            "workflow_status": "awaiting_approval",
                            "classified_intent": canonical_intent,
                        },
                        path=request.url.path,
                    )
                # Security rule: ordinary customer chat messages cannot grant approval.
                AUDIT_LOGGER.record(
                    "unauthorized_action_blocked",
                    "blocked",
                    "CHAT_APPROVAL_ATTEMPT",
                    thread_id=body.thread_id,
                    quote_id=values.get("quote_id"),
                    quote_version=values.get("quote_version"),
                    details={"injection_signals": detect_prompt_injection_signals(body.message)},
                )
                return _safe_json_response(
                    {
                        "reply": (
                            "This quotation is awaiting authorized travel agency staff approval. "
                            "Customer chat messages cannot approve or trigger quotation delivery."
                        ),
                        "pending_action": values.get("pending_action"),
                        "workflow_status": "awaiting_approval",
                        "classified_intent": "UNAUTHORIZED_ACTION",
                        "quote_id": values.get("quote_id"),
                        "quote_version": values.get("quote_version"),
                    },
                    path=request.url.path,
                )
        except HTTPException:
            raise
        except Exception as exc:
            return _handle_chat_exception(request, exc, category="graph_execution_error", thread_id=body.thread_id)

    # Intent-based dispatch for new or idle conversations
    if _CANCEL_OR_RESET_RE.search(body.message):
        return _safe_json_response(_handle_cancel_or_reset(body.thread_id), path=request.url.path)

    if _BUDGET_SUGGEST_RE.search(body.message):
        active_names = get_active_destination_names(data_dir=DATA_DIR)
        catalog_text = ", ".join(active_names) if active_names else "no active destinations loaded"
        pax = extract_traveller_details(body.message)
        budget_match = re.search(
            r"(?:budget(?:\s+of|\s+is)?|under|within|below)\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            body.message,
            re.I,
        )
        known: dict[str, Any] = {}
        missing: list[str] = []
        if budget_match:
            known["budget"] = budget_match.group(1).replace(",", "")
            known["currency"] = "INR"
        else:
            missing.append("total budget (INR)")
        if pax.get("adults") is not None:
            known["adults"] = pax["adults"]
            if pax.get("children") is not None:
                known["children"] = pax["children"]
        elif pax.get("total_travellers") is not None:
            known["total_travellers"] = pax["total_travellers"]
            missing.append("adult vs. child count")
        else:
            missing.append("number of adults and children")
        missing.append("travel dates")
        missing.append("destination preference (hills, beaches, heritage, or backwaters)")

        saved_parts = []
        if known.get("budget"):
            saved_parts.append(f"budget of INR {known['budget']}")
        if known.get("adults"):
            saved_parts.append(f"{known['adults']} adult(s)")
        elif known.get("total_travellers"):
            saved_parts.append(f"{known['total_travellers']} member(s)")
        saved_note = (
            f"I've noted your {', '.join(saved_parts)}. "
            if saved_parts
            else ""
        )
        return _safe_json_response(
            {
                "status": "ok",
                "response_type": "general_answer",
                "reply": (
                    f"{saved_note}Our approved synthetic catalog destinations are: {catalog_text}. "
                    "I cannot confirm which destination fits your budget without verified rate calculations "
                    "using confirmed dates and traveller counts.\n\n"
                    f"To run a deterministic budget check, please share: {', '.join(missing)}."
                ),
                "pending_action": None,
                "workflow_status": "general_travel_answered",
                "classified_intent": "GENERAL_TRAVEL_QUESTION",
                "known_details": known,
                "missing_fields": missing,
            },
            path=request.url.path,
        )

    typo_suggestions = _suggest_destination_typo(body.message)
    if typo_suggestions and not _TRAVEL_KEYWORDS_RE.search(re.sub(r"\btrip\b", "", body.message, flags=re.I)):
        active_names = get_active_destination_names(data_dir=DATA_DIR)
        catalog_text = ", ".join(active_names) if active_names else "none currently loaded"
        suggestion_text = (
            f"Did you mean {typo_suggestions[0]}?"
            if len(typo_suggestions) == 1
            else f"Did you mean one of: {', '.join(typo_suggestions)}?"
        )
        return _safe_json_response(
            {
                "status": "ok",
                "response_type": "clarification",
                "reply": (
                    f"I couldn't find that exact destination in our catalog. "
                    f"{suggestion_text} Our approved destinations are: {catalog_text}."
                ),
                "pending_action": None,
                "workflow_status": "clarification_needed",
                "missing_fields": ["destination"],
                "known_details": {},
            },
            path=request.url.path,
        )

    # Unsupported destination outside the approved catalog: provide unverified general guidance
    candidate_dest = _extract_destination_candidate_from_text(body.message)
    if (
        candidate_dest
        and not typo_suggestions
        and find_destination_in_text(body.message, data_dir=DATA_DIR) is None
        and not match_active_destination(candidate_dest, data_dir=DATA_DIR)
        and re.search(r"\b(?:plan|suggest|give\s+me|trip|tour|vacation|holiday|itinerary)\b", body.message, re.I)
        and not re.search(r"\b(?:policy|cancel|refund|check[- ]?in|quote\s+status)\b", body.message, re.I)
    ):
        gen = handle_general_travel_question(body.message, None, data_dir=DATA_DIR)
        return _safe_json_response(
            {
                "status": "ok",
                "response_type": "general_answer",
                "reply": extract_text_content(gen["reply"]),
                "pending_action": None,
                "workflow_status": "general_travel_answered",
                "classified_intent": "GENERAL_TRAVEL_QUESTION",
                "verified_supplier_rates": False,
            },
            path=request.url.path,
        )

    intent = classify_user_intent(body.message)
    canonical_intent = classify_intent(body.message)

    # Preserve legacy demo commands (e.g. "send Asha: meeting at 5", "find ...")
    if _LEGACY_COMPAT_RE.match(body.message) and not _TRAVEL_KEYWORDS_RE.search(body.message) and intent != "unauthorized_approval":
        try:
            out = graph.invoke({"messages": [HumanMessage(content=body.message)]}, config)
            return _safe_json_response(
                {"reply": out["messages"][-1].content, "pending_action": out.get("pending_action")},
                path=request.url.path,
            )
        except Exception as exc:
            return _handle_chat_exception(request, exc, category="graph_execution_error", thread_id=body.thread_id)

    if intent == "greeting":
        return _safe_json_response(
            {
                "status": "ok",
                "response_type": "greeting",
                "reply": _GREETING_REPLY,
                "pending_action": None,
                "workflow_status": "greeting",
                "classified_intent": "GREETING",
            },
            path=request.url.path,
        )

    if intent == "unauthorized_approval":
        AUDIT_LOGGER.record(
            "unauthorized_action_blocked",
            "blocked",
            "CHAT_APPROVAL_ATTEMPT",
            thread_id=body.thread_id,
            details={"injection_signals": detect_prompt_injection_signals(body.message)},
        )
        return _safe_json_response(
            {
                "reply": (
                    "I cannot send or approve quotations without authorized travel agency staff approval. "
                    "Once a quotation is generated, it enters human review before delivery."
                ),
                "pending_action": None,
                "workflow_status": "blocked_unauthorized_action",
                "classified_intent": "UNAUTHORIZED_ACTION",
            },
            path=request.url.path,
        )

    if intent == "status_query":
        return _safe_json_response(_build_status_reply(body.thread_id), path=request.url.path)

    if intent == "policy_query":
        try:
            return _safe_json_response(
                _handle_rag_policy_response(
                    body.message,
                    extra={"classified_intent": canonical_intent},
                ),
                path=request.url.path,
            )
        except Exception as exc:
            return _handle_chat_exception(request, exc, category="tool_execution_error", thread_id=body.thread_id)

    if intent == "hotel_preference_update":
        try:
            snap = travel_graph.get_state(config)
            existing_trip = (getattr(snap, "values", None) or {}).get("trip_request")
            upd = handle_hotel_preference_update(body.message, existing_trip)
            return _safe_json_response(
                {
                    "reply": upd["reply"],
                    "pending_action": None,
                    "workflow_status": "preference_updated",
                    "classified_intent": "HOTEL_PREFERENCE_UPDATE",
                    "known_details": _known_details_from_trip(upd["updated_trip"]),
                },
                path=request.url.path,
            )
        except Exception as exc:
            return _handle_chat_exception(request, exc, category="tool_execution_error", thread_id=body.thread_id)

    if intent in {"hotel_search", "hotel_rate_search", "transport_search", "sightseeing_search", "itinerary_request", "general_travel_question"}:
        try:
            snap = travel_graph.get_state(config)
            snap_vals = getattr(snap, "values", None) or {}
            existing_trip = snap_vals.get("trip_request")
            catalog_payload = _dispatch_catalog_or_info_intent(
                intent,
                body.message,
                existing_trip,
                workflow_status="answered",
                existing_itinerary=snap_vals.get("itinerary"),
            )
            if catalog_payload is not None:
                return _safe_json_response(catalog_payload, path=request.url.path)
        except Exception as exc:
            return _handle_chat_exception(request, exc, category="tool_execution_error", thread_id=body.thread_id)

    # Route travel enquiries, follow-ups, revisions, and mixed queries through the Day 11 graph
    if intent in {"quotation", "follow_up", "mixed", "revision_request"} or _TRAVEL_KEYWORDS_RE.search(body.message):
        _ACTIVE_TRAVEL_THREADS.add(body.thread_id)
        try:
            snapshot = travel_graph.get_state(config)
            if getattr(snapshot, "values", None):
                out = travel_graph.invoke({"messages": [HumanMessage(content=body.message)]}, config)
            else:
                init_state = create_initial_state(body.message)
                init_state["thread_id"] = body.thread_id
                out = travel_graph.invoke(init_state, config)
            return _safe_json_response(_format_travel_response(out, thread_id=body.thread_id), path=request.url.path)
        except HTTPException:
            raise
        except Exception as exc:
            return _handle_chat_exception(request, exc, category="graph_execution_error", thread_id=body.thread_id)

    # Preserve starter compatibility path for existing demo commands and tests
    # while returning polite scope responses for clearly unrelated questions.
    if intent == "unrelated" and body.message.strip().endswith("?"):
        return _safe_json_response(
            {
                "reply": _UNRELATED_REPLY,
                "pending_action": None,
                "workflow_status": "unrelated",
            },
            path=request.url.path,
        )

    try:
        out = graph.invoke({"messages": [HumanMessage(content=body.message)]}, config)
        return _safe_json_response(
            {"reply": out["messages"][-1].content, "pending_action": out.get("pending_action")},
            path=request.url.path,
        )
    except Exception as exc:
        return _handle_chat_exception(request, exc, category="graph_execution_error", thread_id=body.thread_id)


# ---------------------------------------------------------------------------
# Approval Endpoint (Admin-protected for Travel Quotations)
# ---------------------------------------------------------------------------

@app.post("/approve")
def approve(body: ApproveIn, request: Request):
    config = {"configurable": {"thread_id": body.thread_id}}

    # Resolve decision string cleanly from either `decision` or `approve` bool
    if body.decision is not None:
        decision = body.decision.strip().lower()
        if decision not in _ALLOWED_APPROVAL_DECISIONS:
            AUDIT_LOGGER.record(
                "input_validation_failed",
                "blocked",
                "INVALID_APPROVAL_DECISION",
                thread_id=body.thread_id,
                actor=body.approved_by,
            )
            raise HTTPException(
                status_code=400,
                detail=f"Invalid decision '{body.decision}'. Expected one of: approve, revise, reject.",
            )
    elif body.approve is True:
        decision = "approve"
    else:
        decision = "reject"

    if body.thread_id in _ACTIVE_TRAVEL_THREADS:
        reviewer = _require_admin(request, check_csrf_for_cookie=True)
        effective_actor = body.approved_by.strip() or reviewer
        snapshot = travel_graph.get_state(config)
        next_nodes = tuple(getattr(snapshot, "next", ()) or ())
        if "human_approval_node" in next_nodes:
            out = travel_graph.invoke(
                Command(
                    resume={
                        "decision": decision,
                        "approved_by": effective_actor,
                        "feedback": body.feedback or "",
                    }
                ),
                config,
            )
            return _format_travel_response(
                out,
                thread_id=body.thread_id,
                include_internal_pdf_path=True,
            )
        raise HTTPException(
            status_code=409,
            detail="This quotation is not currently awaiting approval.",
        )

    # If a caller explicitly sends an admin token on the legacy path, validate it.
    if _extract_admin_bearer_or_header(request) is not None:
        _require_admin(request, check_csrf_for_cookie=False)

    # Starter compatibility path for existing demo graph/API tests
    if decision != "approve":
        graph.update_state(config, {"pending_action": None})
        return {"reply": "Okay, I won't do that.", "pending_action": None}
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, config)
    return {"reply": out["messages"][-1].content, "pending_action": out.get("pending_action")}


# ---------------------------------------------------------------------------
# Admin Authentication & Staff Review Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/admin/login")
def admin_login(body: AdminLoginIn, response: Response):
    configured = _get_configured_admin_token()
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="Admin authorization is not configured on this server. Set ADMIN_API_TOKEN.",
        )
    if not hmac.compare_digest(body.token.strip(), configured):
        AUDIT_LOGGER.record("unauthorized_action_blocked", "blocked", "INVALID_ADMIN_LOGIN")
        raise HTTPException(status_code=401, detail="Invalid admin token.")

    session_tok = secrets.token_urlsafe(32)
    csrf_tok = secrets.token_urlsafe(24)
    _ADMIN_SESSIONS[session_tok] = {
        "reviewer_name": body.reviewer_name.strip() or "Travel Agency Reviewer",
        "csrf_token": csrf_tok,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    response.set_cookie(
        key=ADMIN_COOKIE_NAME,
        value=session_tok,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return {
        "authenticated": True,
        "reviewer_name": _ADMIN_SESSIONS[session_tok]["reviewer_name"],
        "csrf_token": csrf_tok,
    }


@app.post("/api/admin/logout")
def admin_logout(request: Request, response: Response):
    admin_cookie = (request.cookies.get(ADMIN_COOKIE_NAME) or "").strip()
    if admin_cookie:
        _ADMIN_SESSIONS.pop(admin_cookie, None)
    response.delete_cookie(key=ADMIN_COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.get("/api/admin/quotations")
def list_admin_quotations(request: Request):
    reviewer = _require_admin(request, check_csrf_for_cookie=False)
    items = [_refresh_quotation_record_status(rec) for rec in _QUOTATION_INDEX.values()]
    items.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    return {
        "reviewer": reviewer,
        "count": len(items),
        "quotations": items,
    }


@app.post("/api/admin/payments/authorize")
def authorize_mock_payment(body: PaymentAuthorizeIn, request: Request):
    """Separate admin authorization required before sandbox payment creation."""
    reviewer = _require_admin(request, check_csrf_for_cookie=True)
    record = APPROVAL_REGISTRY.get(body.quote_id)
    if record is None or record.invalidated or record.status.strip().lower() != "approved":
        raise HTTPException(
            status_code=409,
            detail="Quotation must have a valid, non-invalidated messaging approval before payment authorization.",
        )
    if record.approved_version != body.quote_version:
        raise HTTPException(
            status_code=409,
            detail=f"Approved version mismatch (approved v{record.approved_version}, requested v{body.quote_version}).",
        )
    record.payment_approved = True
    AUDIT_LOGGER.record(
        "approval_granted",
        "allowed",
        "HUMAN_APPROVED_PAYMENT",
        quote_id=body.quote_id,
        quote_version=body.quote_version,
        action_type="create_payment_link",
        actor=body.authorized_by or reviewer,
    )
    return {
        "quote_id": body.quote_id,
        "quote_version": body.quote_version,
        "payment_approved": True,
        "simulated": True,
        "message": "Separate sandbox payment authorization granted. No real payment was initiated.",
    }


# ---------------------------------------------------------------------------
# Controlled PDF Access Endpoints (NO public outputs/ static mount)
# ---------------------------------------------------------------------------

def _find_quotation_record(quote_id: str, version: int | None) -> dict[str, Any] | None:
    if version is not None:
        return _QUOTATION_INDEX.get(f"{quote_id}:v{version}")
    candidates = [
        rec for rec in _QUOTATION_INDEX.values() if rec.get("quote_id") == quote_id
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda r: int(r.get("quote_version", 0)), reverse=True)
    return candidates[0]


@app.get("/api/admin/quotations/{quote_id}/pdf")
def admin_download_pdf(
    quote_id: str,
    request: Request,
    version: int | None = Query(default=None, ge=1),
):
    _require_admin(request, check_csrf_for_cookie=False)
    if not _SAFE_QUOTE_ID_RE.fullmatch(quote_id):
        raise HTTPException(status_code=400, detail="Invalid quotation ID format.")

    rec = _find_quotation_record(quote_id, version)
    if rec is None:
        raise HTTPException(status_code=404, detail="Quotation not found.")

    expected_ver = int(rec["quote_version"])
    filename = rec.get("_pdf_filename") or rec.get("pdf_filename") or f"{quote_id}_v{expected_ver}.pdf"
    expected_name = f"{quote_id}_v{expected_ver}.pdf"
    if filename != expected_name:
        raise HTTPException(status_code=403, detail="Requested file does not belong to this quotation.")

    target = _safe_resolve_output_pdf(filename)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Quotation PDF file is not available.")

    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        filename=target.name,
    )


@app.get("/api/quotes/{quote_id}/pdf")
def customer_download_pdf(
    quote_id: str,
    request: Request,
    version: int | None = Query(default=None, ge=1),
):
    if not _SAFE_QUOTE_ID_RE.fullmatch(quote_id):
        raise HTTPException(status_code=400, detail="Invalid quotation ID format.")

    rec = _find_quotation_record(quote_id, version)
    if rec is None:
        raise HTTPException(status_code=404, detail="Quotation not found.")

    expected_ver = int(rec["quote_version"])
    is_admin, _reviewer, _reason = _is_valid_admin(request)
    if not is_admin:
        # Customer must own the session that created this quotation
        owner_thread_id = rec.get("thread_id")
        if not owner_thread_id:
            raise HTTPException(status_code=403, detail="Access denied.")
        owner_token = _SESSION_OWNERS.get(owner_thread_id)
        caller_token = _extract_session_token(request)
        if not owner_token or not caller_token or not hmac.compare_digest(caller_token, owner_token):
            AUDIT_LOGGER.record(
                "unauthorized_action_blocked",
                "blocked",
                "PDF_SESSION_OWNERSHIP_DENIED",
                quote_id=quote_id,
                quote_version=expected_ver,
            )
            raise HTTPException(status_code=403, detail="Access denied. You do not own this quotation.")

        # Customers may only download APPROVED, non-invalidated quotation versions
        approval = APPROVAL_REGISTRY.get(quote_id)
        if (
            approval is None
            or approval.invalidated
            or approval.status.strip().lower() != "approved"
            or approval.approved_version != expected_ver
            or is_approval_expired(approval)
        ):
            AUDIT_LOGGER.record(
                "unauthorized_action_blocked",
                "blocked",
                "UNAPPROVED_PDF_ACCESS_BLOCKED",
                quote_id=quote_id,
                quote_version=expected_ver,
            )
            raise HTTPException(
                status_code=403,
                detail="This quotation draft has not yet been approved for customer download.",
            )

    filename = rec.get("_pdf_filename") or rec.get("pdf_filename") or f"{quote_id}_v{expected_ver}.pdf"
    expected_name = f"{quote_id}_v{expected_ver}.pdf"
    if filename != expected_name:
        raise HTTPException(status_code=403, detail="Requested file does not belong to this quotation.")

    target = _safe_resolve_output_pdf(filename)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Quotation PDF file is not available.")

    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        filename=target.name,
    )
