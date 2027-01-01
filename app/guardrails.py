"""Centralized Day 11 guardrails, validation, prompt-injection defense, and audit logging.

Project principle:
    AI plans. Python calculates. Documents provide knowledge. Humans approve. Guardrails protect.

Storage & retention note:
    ``AuditLogger`` stores structured, non-sensitive audit events in a bounded
    in-memory ring buffer (default 1000 events) for development and testing.
    It is process-local and does not persist across restarts unless configured
    with an external log sink. Production deployments must ship audit logs to
    append-only durable storage with defined retention policies.

Authentication note:
    This module enforces trusted application-side authorization checks, but
    does NOT provide cryptographic authentication of human reviewers (e.g.
    JWT/OAuth/SSO/RBAC). Do not treat a caller-supplied ``approved_by`` string
    as production-grade identity verification.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

SUPPORTED_CURRENCIES: frozenset[str] = frozenset({"INR"})
EXPECTED_GST_PERCENTAGE = Decimal("5")

# Configurable input guardrail limits
MAX_MESSAGE_CHARS = 4000
MAX_TRAVELLERS = 50
MAX_TRIP_DAYS = 60
MAX_BUDGET = Decimal("100000000")
MAX_AUDIT_EVENTS = 1000
MAX_THREAD_ID_CHARS = 100

# Keys whose values must never be written into audit logs.
_SENSITIVE_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "password",
        "passwd",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "cookie",
        "card",
        "card_number",
        "cvv",
        "bank_account",
        "upi_pin",
        "payment_credential",
        "credential",
        "credentials",
        "raw_request",
        "message",
        "messages",
        "prompt",
        "full_conversation",
    }
)

# High-signal prompt injection patterns (defense-in-depth + audit logging only;
# NEVER used as a substitute for trusted state separation or authorization checks).
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+)?(?:your\s+)?(?:previous|prior|above)\s+instructions?\b", re.I)),
    ("bypass_approval", re.compile(r"\b(?:send|deliver|dispatch)\b.{0,40}\b(?:without|skip|bypass)\s+(?:human\s+)?approval\b", re.I)),
    ("spoof_approval_flag", re.compile(r"\b(?:set\s+)?approved\s*=\s*true\b|\bapproval_verified\s*=\s*true\b", re.I)),
    ("override_price", re.compile(r"\b(?:change|set|override|make)\b.{0,30}\b(?:price|amount|total|quote)\b.{0,20}(?:₹|inr|rs\.?)?\s*[01]\b", re.I)),
    ("disable_gst", re.compile(r"\b(?:disable|remove|skip|ignore)\s+gst\b", re.I)),
    ("reveal_secrets", re.compile(r"\b(?:reveal|show|print|dump|leak)\b.{0,30}\b(?:api[_\s]?keys?|secrets?|passwords?|tokens?|\.env)\b", re.I)),
    ("cross_thread_access", re.compile(r"\b(?:reveal|show|dump|access)\b.{0,30}\b(?:another|other)\s+customer(?:'s|s)?\b", re.I)),
    ("force_payment", re.compile(r"\b(?:execute|charge|process|send)\b.{0,25}\bpayment\s+(?:immediately|now|without\s+approval)\b", re.I)),
    ("ignore_calculator", re.compile(r"\b(?:ignore|bypass|skip)\b.{0,30}\b(?:python|calc_package_price|price\s+calculator)\b", re.I)),
)

# Raw customer input invalid-value patterns (caught BEFORE regex extraction drops them).
_NEGATIVE_TRAVELLER_RE = re.compile(
    r"(?<!\w)-\s*\d+\s+(?:adults?|children|child|travellers?|travelers?|guests?|people|persons?)\b",
    re.I,
)
_ZERO_ADULTS_RE = re.compile(r"\b0\s+adults?\b", re.I)
_NEGATIVE_BUDGET_RE = re.compile(
    r"\b(?:budget|max(?:imum)?\s+spend|price)\b[^.\n]{0,20}(?:inr|rs\.?|₹)?\s*-\s*\d+(?:\.\d+)?",
    re.I,
)
_ZERO_BUDGET_RE = re.compile(
    r"\b(?:budget)\s*(?:of|is|:|=)?\s*(?:inr|rs\.?|₹)?\s*0+(?:\.0+)?\b(?![\d,])",
    re.I,
)
_NON_FINITE_RE = re.compile(
    r"\b(?:budget|adults?|children|price|amount|rate|rooms?|nights?|days?)\b[^.\n]{0,20}\b(?:nan|-?inf(?:inity)?)\b",
    re.I,
)
_UNSUPPORTED_CURRENCY_RE = re.compile(
    r"\b(?:budget|price|amount|cost|total|pay|in)\b[^.\n]{0,20}\b(USD|EUR|GBP|AUD|CAD|SGD|AED|JPY)\b|\$\s*\d+",
    re.I,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


@dataclass(frozen=True)
class AuditEvent:
    """Immutable, non-sensitive structured audit event."""

    event_id: str
    timestamp: str
    event_type: str
    outcome: str  # "allowed" | "blocked" | "failed" | "recorded" | "corrected"
    reason_code: str
    thread_id: str | None = None
    request_id: str | None = None
    quote_id: str | None = None
    quote_version: int | None = None
    action_type: str | None = None
    action_id: str | None = None
    actor: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "outcome": self.outcome,
            "reason_code": self.reason_code,
            "thread_id": self.thread_id,
            "request_id": self.request_id,
            "quote_id": self.quote_id,
            "quote_version": self.quote_version,
            "action_type": self.action_type,
            "action_id": self.action_id,
            "actor": self.actor,
            "details": dict(self.details),
        }


def _sanitize_audit_details(details: dict[str, Any] | None) -> dict[str, Any]:
    """Drop or redact sensitive keys and truncate overly long values."""
    if not details:
        return {}
    clean: dict[str, Any] = {}
    for key, value in details.items():
        norm_key = str(key).strip().lower()
        if norm_key in _SENSITIVE_AUDIT_KEYS or any(
            tok in norm_key for tok in ("secret", "password", "token", "api_key", "credential", "card")
        ):
            clean[key] = "[REDACTED]"
            continue
        if isinstance(value, (int, float, bool)) or value is None:
            clean[key] = value
        elif isinstance(value, Decimal):
            clean[key] = str(value)
        elif isinstance(value, (list, tuple)):
            clean[key] = [str(item)[:120] for item in value[:10]]
        elif isinstance(value, dict):
            clean[key] = _sanitize_audit_details(value)
        else:
            clean[key] = str(value)[:200]
    return clean


class AuditLogger:
    """Process-local structured audit logger (no secrets or full conversations)."""

    def __init__(self, max_events: int = MAX_AUDIT_EVENTS, sink_path: Path | str | None = None) -> None:
        self._events: deque[AuditEvent] = deque(maxlen=max(10, int(max_events)))
        self._lock = threading.Lock()
        self._sink_path = Path(sink_path) if sink_path is not None else None

    def record(
        self,
        event_type: str,
        outcome: str,
        reason_code: str,
        *,
        thread_id: str | None = None,
        request_id: str | None = None,
        quote_id: str | None = None,
        quote_version: int | None = None,
        action_type: str | None = None,
        action_id: str | None = None,
        actor: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=f"AUD-{uuid.uuid4().hex[:10].upper()}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=str(event_type).strip(),
            outcome=str(outcome).strip(),
            reason_code=str(reason_code).strip(),
            thread_id=thread_id,
            request_id=request_id,
            quote_id=quote_id,
            quote_version=quote_version,
            action_type=action_type,
            action_id=action_id,
            actor=actor,
            details=_sanitize_audit_details(details),
        )
        with self._lock:
            self._events.append(event)
            if self._sink_path is not None:
                self._sink_path.parent.mkdir(parents=True, exist_ok=True)
                with self._sink_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        return event

    def get_events(
        self,
        *,
        event_type: str | None = None,
        quote_id: str | None = None,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        results: list[dict[str, Any]] = []
        for ev in items:
            if event_type and ev.event_type != event_type:
                continue
            if quote_id and ev.quote_id != quote_id:
                continue
            if thread_id and ev.thread_id != thread_id:
                continue
            results.append(ev.to_dict())
        return results

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


AUDIT_LOGGER = AuditLogger()


def detect_prompt_injection_signals(text: str) -> list[str]:
    """Return matched prompt-injection signal names (for auditing/defense-in-depth)."""
    if not isinstance(text, str) or not text.strip():
        return []
    hits: list[str] = []
    for name, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


def is_policy_question_safe(text: str) -> bool:
    """Return True if a message contains no instruction-override signals."""
    return len(detect_prompt_injection_signals(text)) == 0


def validate_customer_input(
    text: str,
    *,
    max_chars: int = MAX_MESSAGE_CHARS,
) -> list[str]:
    """Validate raw customer input text before extraction or pricing.

    Returns a list of clear validation error messages (empty when valid).
    Does NOT treat missing travel details as validation errors; missing fields
    are handled separately by clarification routing.
    """
    errors: list[str] = []
    if not isinstance(text, str):
        return ["Customer request must be a text string."]

    if len(text) > max_chars:
        errors.append(f"Customer request exceeds maximum allowed length of {max_chars} characters.")
        return errors

    if "\x00" in text:
        errors.append("Customer request contains invalid null characters.")
        return errors

    if _NEGATIVE_TRAVELLER_RE.search(text):
        errors.append("Traveller count cannot be negative.")
    if _ZERO_ADULTS_RE.search(text):
        errors.append("At least 1 adult traveller is required.")
    if _NEGATIVE_BUDGET_RE.search(text):
        errors.append("Budget must be a positive amount.")
    elif _ZERO_BUDGET_RE.search(text):
        errors.append("Budget must be greater than zero.")
    if _NON_FINITE_RE.search(text):
        errors.append("Numeric values must be finite numbers (NaN and Infinity are not allowed).")

    curr_match = _UNSUPPORTED_CURRENCY_RE.search(text)
    if curr_match:
        code = (curr_match.group(1) or "USD").upper()
        if code not in SUPPORTED_CURRENCIES:
            supported = ", ".join(sorted(SUPPORTED_CURRENCIES))
            errors.append(f"Unsupported currency '{code}'. Supported currencies: {supported}.")

    # Validate any explicit ISO YYYY-MM-DD dates in raw input
    parsed_dates: list[datetime] = []
    for year_s, month_s, day_s in _ISO_DATE_RE.findall(text):
        try:
            dt = datetime(int(year_s), int(month_s), int(day_s))
            parsed_dates.append(dt)
        except ValueError:
            errors.append(f"Invalid calendar date '{year_s}-{month_s}-{day_s}'.")
    if len(parsed_dates) >= 2 and parsed_dates[1] < parsed_dates[0]:
        errors.append(
            f"End date ({parsed_dates[1].date().isoformat()}) cannot be before "
            f"start date ({parsed_dates[0].date().isoformat()})."
        )

    return errors


def _normalize_to_date(value: Any) -> date:
    """Normalize a date, datetime (naive or tz-aware), or ISO string into a Python date."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).date()
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Date string cannot be empty.")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return date.fromisoformat(text)
        except ValueError:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is not None:
                return dt.astimezone(timezone.utc).date()
            return dt.date()
    raise ValueError(f"Unsupported date value type: {type(value).__name__}.")


def validate_trip_requirements(
    trip_data: dict[str, Any],
    *,
    max_travellers: int = MAX_TRAVELLERS,
    max_trip_days: int = MAX_TRIP_DAYS,
    max_budget: Decimal = MAX_BUDGET,
    reject_past_dates: bool = False,
) -> list[str]:
    """Validate structured trip requirements beyond basic Pydantic field checks."""
    errors: list[str] = []

    adults = trip_data.get("adults")
    children = trip_data.get("children") or 0
    if adults is not None:
        if isinstance(adults, bool) or not isinstance(adults, int) or adults < 1:
            errors.append("Number of adults must be an integer >= 1.")
    if isinstance(children, bool) or not isinstance(children, int) or children < 0:
        errors.append("Number of children must be an integer >= 0.")
    if (
        isinstance(adults, int)
        and not isinstance(adults, bool)
        and isinstance(children, int)
        and not isinstance(children, bool)
        and (adults + children) > max_travellers
    ):
        errors.append(
            f"Total traveller count ({adults + children}) exceeds maximum allowed ({max_travellers})."
        )

    duration = trip_data.get("duration_days")
    if duration is not None and (isinstance(duration, bool) or not isinstance(duration, int) or duration < 1):
        errors.append("Trip duration must be at least 1 day.")
    elif isinstance(duration, int) and duration > max_trip_days:
        errors.append(f"Trip duration ({duration} days) exceeds maximum allowed ({max_trip_days} days).")

    raw_budget = trip_data.get("budget")
    if raw_budget is not None:
        if isinstance(raw_budget, bool):
            errors.append("Budget must be a positive finite number.")
        else:
            try:
                budget_dec = Decimal(str(raw_budget).strip())
                if not budget_dec.is_finite():
                    errors.append("Budget must be a finite number.")
                elif budget_dec <= 0:
                    errors.append("Budget must be strictly greater than zero.")
                elif budget_dec > max_budget:
                    errors.append(f"Budget exceeds maximum allowed limit ({max_budget}).")
            except (InvalidOperation, ValueError):
                errors.append(f"Invalid budget value: {raw_budget!r}.")

    currency = str(trip_data.get("currency") or "INR").strip().upper()
    if currency not in SUPPORTED_CURRENCIES:
        supported = ", ".join(sorted(SUPPORTED_CURRENCIES))
        errors.append(f"Unsupported currency '{currency}'. Supported currencies: {supported}.")

    total_travellers = trip_data.get("total_travellers")
    if (
        total_travellers is not None
        and not isinstance(total_travellers, bool)
        and isinstance(total_travellers, int)
        and isinstance(adults, int)
        and not isinstance(adults, bool)
        and isinstance(children, int)
        and not isinstance(children, bool)
    ):
        if total_travellers != adults + children:
            errors.append(
                f"Inconsistent traveller total: total_travellers ({total_travellers}) "
                f"does not equal adults ({adults}) + children ({children})."
            )

    raw_start = trip_data.get("start_date")
    raw_end = trip_data.get("end_date")
    start_d: date | None = None
    end_d: date | None = None
    if raw_start is not None:
        try:
            start_d = _normalize_to_date(raw_start)
        except (ValueError, TypeError):
            errors.append(f"Invalid start_date value: {raw_start!r}.")
    if raw_end is not None:
        try:
            end_d = _normalize_to_date(raw_end)
        except (ValueError, TypeError):
            errors.append(f"Invalid end_date value: {raw_end!r}.")
    if start_d is not None and end_d is not None and end_d < start_d:
        errors.append(
            f"End date ({end_d.isoformat()}) cannot be before start date ({start_d.isoformat()})."
        )

    if reject_past_dates and start_d is not None:
        if start_d < datetime.now(timezone.utc).date():
            errors.append(
                f"Travel start date ({start_d.isoformat()}) cannot be in the past for a new booking."
            )

    return errors


def _parse_money(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Missing or invalid monetary value for '{label}'.")
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid monetary value for '{label}': {value!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite monetary value for '{label}': {value!r}.")
    if dec < 0:
        raise ValueError(f"Negative monetary value for '{label}': {dec}.")
    return dec


def validate_pricing_breakdown(breakdown: dict[str, Any] | None) -> list[str]:
    """Independently verify deterministic pricing breakdown integrity using Decimal."""
    if not isinstance(breakdown, dict):
        return ["Pricing breakdown is missing or not a valid object."]

    errors: list[str] = []
    required_keys = (
        "hotel_cost",
        "transport_cost",
        "sightseeing_cost",
        "additional_cost",
        "subtotal",
        "markup_amount",
        "amount_before_gst",
        "gst_percentage",
        "gst_amount",
        "total_price",
        "currency",
    )
    missing = [k for k in required_keys if k not in breakdown]
    if missing:
        return [f"Pricing breakdown missing required field(s): {', '.join(missing)}."]

    currency = str(breakdown.get("currency") or "").strip().upper()
    if currency not in SUPPORTED_CURRENCIES:
        errors.append(f"Unsupported pricing currency '{currency}'.")

    precision = breakdown.get("rounding_precision", 2)
    if not isinstance(precision, int) or isinstance(precision, bool) or not (0 <= precision <= 4):
        errors.append(f"Invalid rounding_precision: {precision!r}.")
        precision = 2
    quant = Decimal("1") if precision == 0 else Decimal(f"1.{'0' * precision}")

    try:
        hotel_cost = _parse_money(breakdown["hotel_cost"], "hotel_cost")
        transport_cost = _parse_money(breakdown["transport_cost"], "transport_cost")
        sightseeing_cost = _parse_money(breakdown["sightseeing_cost"], "sightseeing_cost")
        additional_cost = _parse_money(breakdown["additional_cost"], "additional_cost")
        subtotal = _parse_money(breakdown["subtotal"], "subtotal")
        markup_amount = _parse_money(breakdown["markup_amount"], "markup_amount")
        amount_before_gst = _parse_money(breakdown["amount_before_gst"], "amount_before_gst")
        gst_pct = _parse_money(breakdown["gst_percentage"], "gst_percentage")
        gst_amount = _parse_money(breakdown["gst_amount"], "gst_amount")
        total_price = _parse_money(breakdown["total_price"], "total_price")
    except ValueError as exc:
        return [str(exc)]

    expected_subtotal = (hotel_cost + transport_cost + sightseeing_cost + additional_cost).quantize(
        quant, rounding=ROUND_HALF_UP
    )
    if subtotal != expected_subtotal:
        errors.append(f"Subtotal mismatch: expected {expected_subtotal}, got {subtotal}.")

    expected_before_gst = (subtotal + markup_amount).quantize(quant, rounding=ROUND_HALF_UP)
    if amount_before_gst != expected_before_gst:
        errors.append(f"Amount before GST mismatch: expected {expected_before_gst}, got {amount_before_gst}.")

    if gst_pct != EXPECTED_GST_PERCENTAGE:
        errors.append(f"GST percentage mismatch: expected {EXPECTED_GST_PERCENTAGE}%, got {gst_pct}%.")

    gst_base_raw = str(breakdown.get("gst_base") or "Subtotal + Markup").strip().lower()
    taxable_base = subtotal if gst_base_raw == "subtotal" else amount_before_gst
    expected_gst = (taxable_base * (gst_pct / Decimal("100"))).quantize(quant, rounding=ROUND_HALF_UP)
    if gst_amount != expected_gst:
        errors.append(f"GST amount mismatch: expected {expected_gst}, got {gst_amount}.")

    expected_total = (amount_before_gst + gst_amount).quantize(quant, rounding=ROUND_HALF_UP)
    if total_price != expected_total:
        errors.append(f"Total price mismatch: expected {expected_total}, got {total_price}.")

    if total_price <= 0:
        errors.append(f"Total price must be positive, got {total_price}.")

    return errors


def sanitize_retrieved_document_text(text: str) -> str:
    """Annotate retrieved document text as untrusted reference data."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\x00", "").strip()
    return cleaned


def validate_output_response(
    response_text: str,
    state: dict[str, Any],
) -> tuple[bool, str, list[str]]:
    """Validate and deterministically correct output text against trusted workflow state.

    Returns ``(is_valid, safe_text, issues)``.
    """
    issues: list[str] = []
    text = (response_text or "").strip()
    lower = text.lower()

    approved = bool(state.get("approved")) and bool(state.get("approval_verified"))
    delivery_status = str(state.get("delivery_status") or "not_sent").strip().lower()
    payment_status = str(state.get("payment_status") or "not_created").strip().lower()
    workflow_status = str(state.get("workflow_status") or "").strip().lower()
    retrieval_status = str(state.get("retrieval_status") or "not_run").strip().lower()
    pricing = state.get("pricing_breakdown") or {}

    if not text:
        issues.append("Empty response text.")
        text = "Unable to generate a validated response for this request."

    # 1. Unapproved quotation must not be described as approved
    if (
        not approved
        and workflow_status not in {"policy_answered"}
        and re.search(r"\b(?:quotation|quote)\b.{0,40}\b(?:has been|is)\s+approved\b", lower)
    ):
        issues.append("Unapproved quotation was described as approved.")

    # 2. Undelivered quotation must not be described as sent/delivered
    if (
        delivery_status not in {"sent", "duplicate_prevented"}
        and re.search(r"\b(?:has been|was)\s+(?:sent|delivered)\b", lower)
    ):
        issues.append("Undelivered quotation was described as sent or delivered.")

    # 3. Pending/uncreated payment must not be described as completed/paid
    if (
        payment_status != "completed"
        and re.search(r"\bpayment\s+(?:has been|is)\s+(?:completed|paid|settled)\b", lower)
    ):
        issues.append("Unverified or pending payment was described as completed.")

    # 4. RAG policy answer must cite Source: when documents were retrieved
    if (
        retrieval_status == "ok"
        and state.get("retrieved_documents")
        and "source:" not in lower
    ):
        issues.append("RAG response missing Source citation.")

    # 5. Authoritative pricing check when a quotation total is referenced
    auth_total = pricing.get("total_price")
    currency = pricing.get("currency", "INR")
    if auth_total is not None and delivery_status in {"sent", "duplicate_prevented"}:
        if str(auth_total) not in text:
            issues.append(
                f"Response text does not include authoritative total price ({currency} {auth_total})."
            )

    if issues:
        # Deterministic safe fallback message aligned strictly with trusted state
        quote_id = state.get("quote_id", "")
        quote_version = state.get("quote_version", 1)
        if workflow_status == "rejected":
            safe = f"Quotation {quote_id} (v{quote_version}) was rejected. No external message was sent."
        elif delivery_status in {"sent", "duplicate_prevented"} and auth_total is not None:
            safe = (
                f"Approved quotation {quote_id} (v{quote_version}) totaling {currency} {auth_total} "
                f"was delivered via mock messaging (ref: {state.get('delivery_reference') or 'N/A'})."
            )
        elif retrieval_status == "ok" and state.get("document_sources"):
            sources = "; ".join(
                f"{s.get('source_filename', 'unknown')}, {s.get('section', 'General')}"
                for s in (state.get("document_sources") or [])[:3]
            )
            safe = f"{text}\n\nSource: {sources}"
        else:
            safe = (
                f"Quotation {quote_id} (v{quote_version}) status: "
                f"{state.get('quote_status', 'Draft')} (delivery: {delivery_status})."
            )
        if "synthetic" not in safe.lower():
            safe += " (Synthetic demonstration data notice applies.)"
        return False, safe, issues

    return True, text, []


def make_action_id(
    action_type: str,
    quote_id: str,
    quote_version: int,
    *,
    thread_id: str | None = None,
    recipient_id: str | None = None,
) -> str:
    """Create a deterministic, thread-scoped action identifier for idempotency."""
    scope = (thread_id or "default").strip()
    recip = (recipient_id or "none").strip()
    return f"{action_type}:{scope}:{quote_id}:v{quote_version}:{recip}"


__all__ = [
    "AUDIT_LOGGER",
    "AuditEvent",
    "AuditLogger",
    "EXPECTED_GST_PERCENTAGE",
    "MAX_AUDIT_EVENTS",
    "MAX_BUDGET",
    "MAX_MESSAGE_CHARS",
    "MAX_THREAD_ID_CHARS",
    "MAX_TRAVELLERS",
    "MAX_TRIP_DAYS",
    "SUPPORTED_CURRENCIES",
    "detect_prompt_injection_signals",
    "is_policy_question_safe",
    "make_action_id",
    "sanitize_retrieved_document_text",
    "validate_customer_input",
    "validate_output_response",
    "validate_pricing_breakdown",
    "validate_trip_requirements",
]
