"""Optional sandbox mock payment tool (Day 7).

NOTE: Per PROBLEM.md, live online payment processing is outside the official
core project scope. This module provides a mock-only sandbox implementation
that never processes real payments, never stores card/banking credentials,
and never generates fake live payment URLs.
"""
from __future__ import annotations

import json
import uuid
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

from langchain_core.tools import tool

from app.guardrails import AUDIT_LOGGER, AuditLogger, make_action_id
from app.tools.messaging import ApprovalRegistry, TRUSTED_APPROVALS, is_approval_expired

SUPPORTED_PAYMENT_CURRENCIES = frozenset({"INR"})


class PaymentStore:
    """In-memory mock payment ledger with idempotency support."""

    def __init__(self) -> None:
        self._by_key: dict[str, dict[str, Any]] = {}
        self._by_ref: dict[str, dict[str, Any]] = {}

    def get_by_key(self, key: str) -> dict[str, Any] | None:
        return self._by_key.get(key)

    def get_by_ref(self, ref: str) -> dict[str, Any] | None:
        return self._by_ref.get(ref)

    def put(self, key: str, record: dict[str, Any]) -> None:
        self._by_key[key] = dict(record)
        if record.get("payment_reference"):
            self._by_ref[record["payment_reference"]] = dict(record)

    def clear(self) -> None:
        self._by_key.clear()
        self._by_ref.clear()


PAYMENT_STORE = PaymentStore()


def _parse_positive_amount(raw: Any, label: str = "amount") -> Decimal:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Invalid {label}: {raw!r}.")
    try:
        dec = Decimal(str(raw).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid {label}: {raw!r}.") from exc
    if not dec.is_finite() or dec <= 0:
        raise ValueError(f"{label} must be strictly positive, got {dec}.")
    return dec.quantize(Decimal("0.01"))


def _mock_payment_provider(quote_id: str, quote_version: int, amount: Decimal, currency: str) -> dict[str, Any]:
    ref = f"MOCK-PAY-{quote_id}-v{quote_version}-{uuid.uuid4().hex[:8].upper()}"
    return {
        "provider": "mock_payment_sandbox",
        "simulated": True,
        "payment_reference": ref,
        "status": "pending",
        "amount": f"{amount:.2f}",
        "currency": currency,
        "payment_url": None,
        "is_live_url": False,
    }


def create_payment_link_data(
    quote_id: str,
    quote_version: int,
    currency: str = "INR",
    expected_amount: Decimal | int | float | str | None = None,
    *,
    approval_registry: ApprovalRegistry | None = None,
    payment_store: PaymentStore | None = None,
    provider: Callable[[str, int, Decimal, str], dict[str, Any]] | None = None,
    idempotency_key: str | None = None,
    thread_id: str | None = None,
    recipient_id: str | None = None,
    action_id: str | None = None,
    audit_logger: AuditLogger | None = None,
) -> dict[str, Any]:
    """Create a mock pending payment request bound to a separately approved quotation."""
    registry = approval_registry if approval_registry is not None else TRUSTED_APPROVALS
    store = payment_store if payment_store is not None else PAYMENT_STORE
    create_fn = provider if provider is not None else _mock_payment_provider
    auditor = audit_logger if audit_logger is not None else AUDIT_LOGGER

    try:
        if not isinstance(quote_id, str) or not quote_id.strip():
            raise ValueError("quote_id must be a non-empty string.")
        qid = quote_id.strip()
        if isinstance(quote_version, bool) or not isinstance(quote_version, int) or quote_version < 1:
            raise ValueError("quote_version must be an integer >= 1.")
        norm_currency = str(currency).strip().upper()
        if norm_currency not in SUPPORTED_PAYMENT_CURRENCIES:
            raise ValueError(f"Unsupported payment currency '{norm_currency}'. Only INR is supported.")
    except ValueError as exc:
        return {
            "status": "error",
            "simulated": True,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": str(exc),
            "message": str(exc),
        }

    # Trusted separate authorization checks
    auditor.record(
        "payment_request_attempted",
        "recorded",
        "PAYMENT_ATTEMPT",
        thread_id=thread_id,
        quote_id=qid,
        quote_version=quote_version,
        action_type="create_payment_link",
        action_id=action_id,
    )

    approval = registry.get(qid)
    if approval is None:
        msg = f"Payment blocked: quotation '{qid}' has no trusted approval record."
        auditor.record(
            "unauthorized_action_blocked",
            "blocked",
            "NO_PAYMENT_APPROVAL",
            thread_id=thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=action_id,
        )
        return {
            "status": "blocked",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    if approval.invalidated or approval.status.strip().lower() != "approved" or approval.approved_version != quote_version:
        msg = (
            f"Payment blocked: quotation '{qid}' v{quote_version} does not match "
            f"an approved version (status={approval.status}, approved_version=v{approval.approved_version})."
        )
        auditor.record(
            "unauthorized_action_blocked",
            "blocked",
            "PAYMENT_VERSION_OR_STATUS_INVALID",
            thread_id=thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=action_id,
        )
        return {
            "status": "blocked",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    if is_approval_expired(approval):
        msg = f"Payment blocked: approval for quotation '{qid}' has expired."
        auditor.record(
            "unauthorized_action_blocked",
            "blocked",
            "PAYMENT_APPROVAL_EXPIRED",
            thread_id=thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=action_id,
        )
        return {
            "status": "blocked",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    if approval.thread_id and thread_id and approval.thread_id != thread_id:
        msg = f"Payment blocked: approval thread mismatch for quotation '{qid}'."
        auditor.record(
            "unauthorized_action_blocked",
            "blocked",
            "PAYMENT_THREAD_MISMATCH",
            thread_id=thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=action_id,
        )
        return {
            "status": "blocked",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    if recipient_id and approval.recipient_id.strip() != recipient_id.strip():
        msg = f"Payment blocked: recipient mismatch for quotation '{qid}'."
        auditor.record(
            "unauthorized_action_blocked",
            "blocked",
            "PAYMENT_RECIPIENT_MISMATCH",
            thread_id=thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=action_id,
        )
        return {
            "status": "blocked",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    if not approval.payment_approved:
        msg = (
            f"Payment blocked: separate payment-link authorization has not been granted "
            f"for quotation '{qid}' v{quote_version}."
        )
        auditor.record(
            "unauthorized_action_blocked",
            "blocked",
            "MISSING_SEPARATE_PAYMENT_APPROVAL",
            thread_id=thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=action_id,
        )
        return {
            "status": "blocked",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    try:
        trusted_amount = _parse_positive_amount(approval.total_price, "approved total_price")
        if expected_amount is not None:
            requested = _parse_positive_amount(expected_amount, "expected_amount")
            if requested != trusted_amount:
                raise ValueError(
                    f"Amount mismatch: requested {norm_currency} {requested:.2f} does not match "
                    f"approved quotation amount {norm_currency} {trusted_amount:.2f}."
                )
    except ValueError as exc:
        return {
            "status": "error",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": str(exc),
            "message": str(exc),
        }

    resolved_action_id = action_id or make_action_id(
        "create_payment_link",
        qid,
        quote_version,
        thread_id=thread_id or approval.thread_id,
        recipient_id=recipient_id or approval.recipient_id,
    )
    idem_key = idempotency_key or f"pay:{qid}:v{quote_version}:{trusted_amount:.2f}:{norm_currency}"
    existing = store.get_by_key(idem_key)
    if existing is not None:
        auditor.record(
            "duplicate_action_blocked",
            "blocked",
            "DUPLICATE_PAYMENT_REQUEST",
            thread_id=thread_id or approval.thread_id,
            quote_id=qid,
            quote_version=quote_version,
            action_type="create_payment_link",
            action_id=resolved_action_id,
        )
        dup = dict(existing)
        dup["duplicate"] = True
        dup["message"] = (
            f"Duplicate payment request prevented for quotation '{qid}' v{quote_version} "
            f"(existing ref: {existing.get('payment_reference')})."
        )
        return dup

    try:
        resp = create_fn(qid, quote_version, trusted_amount, norm_currency)
    except Exception:
        msg = "Mock payment provider failed. No payment was processed."
        return {
            "status": "failed",
            "simulated": True,
            "quote_id": qid,
            "quote_version": quote_version,
            "payment_reference": None,
            "payment_url": None,
            "is_live_url": False,
            "error": msg,
            "message": msg,
        }

    result = {
        "status": "pending",
        "simulated": True,
        "duplicate": False,
        "provider": resp.get("provider", "mock_payment_sandbox"),
        "payment_reference": resp["payment_reference"],
        "quote_id": qid,
        "quote_version": quote_version,
        "amount": f"{trusted_amount:.2f}",
        "currency": norm_currency,
        "payment_url": None,
        "is_live_url": False,
        "idempotency_key": idem_key,
        "action_id": resolved_action_id,
        "error": None,
        "message": (
            f"(sandbox) Created pending mock payment reference {resp['payment_reference']} "
            f"for {norm_currency} {trusted_amount:.2f}. No real payment URL was generated."
        ),
    }
    store.put(idem_key, result)
    auditor.record(
        "payment_request_created_mock",
        "allowed",
        "MOCK_PAYMENT_PENDING",
        thread_id=thread_id or approval.thread_id,
        quote_id=qid,
        quote_version=quote_version,
        action_type="create_payment_link",
        action_id=resolved_action_id,
        actor=approval.approved_by,
        details={"amount": result["amount"], "currency": norm_currency, "status": "pending"},
    )
    return result


def get_payment_status_data(
    payment_reference: str,
    *,
    payment_store: PaymentStore | None = None,
) -> dict[str, Any]:
    """Retrieve the current status of a mock payment reference."""
    store = payment_store if payment_store is not None else PAYMENT_STORE
    if not isinstance(payment_reference, str) or not payment_reference.strip():
        return {
            "status": "error",
            "simulated": True,
            "payment_reference": payment_reference,
            "error": "payment_reference must be a non-empty string.",
            "message": "payment_reference must be a non-empty string.",
        }
    record = store.get_by_ref(payment_reference.strip())
    if record is None:
        return {
            "status": "not_found",
            "simulated": True,
            "payment_reference": payment_reference.strip(),
            "error": None,
            "message": f"No mock payment found for reference '{payment_reference.strip()}'.",
        }
    return dict(record)


@tool
def create_payment_link(
    quote_id: str,
    quote_version: int,
    currency: str = "INR",
    expected_amount: float | None = None,
) -> str:
    """Create a mock pending payment request for a separately approved quotation.

    Sandbox extension only: never processes real payments or returns live URLs.
    Requires trusted human approval for payment creation before execution.
    """
    result = create_payment_link_data(
        quote_id=quote_id,
        quote_version=quote_version,
        currency=currency,
        expected_amount=expected_amount,
    )
    return json.dumps(result, ensure_ascii=False)


@tool
def get_payment_status(payment_reference: str) -> str:
    """Look up the status of a mock payment reference in the sandbox ledger."""
    result = get_payment_status_data(payment_reference=payment_reference)
    return json.dumps(result, ensure_ascii=False)
