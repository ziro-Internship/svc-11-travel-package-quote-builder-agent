"""Simulated quotation messaging tool with trusted human approval safeguards.

Preserves compatibility with the starter send_message(to, text) tool while
enforcing version-bound, recipient-bound, and document-bound human approval,
PDF verification, idempotency, and mock-only delivery for quotations.

IMPORTANT: Neither the LLM nor tool input arguments can grant approval.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
_RECIPIENT_RE = re.compile(r"^[A-Za-z0-9+_@.\-]{3,100}$")
_SAFE_CREDENTIAL_MSG = "Messaging provider error occurred. No credentials were exposed."


@dataclass
class ApprovalRecord:
    """Trusted server-side approval record (never populated from LLM tool args)."""

    quote_id: str
    approved_version: int
    status: str  # "Approved", "Rejected", "Pending Approval"
    recipient_id: str
    pdf_path: str
    approved_by: str
    approved_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_price: str | None = None
    currency: str = "INR"
    payment_approved: bool = False
    calendar_approved: bool = False
    document_sha256: str | None = None


class ApprovalRegistry:
    """In-memory trusted registry for human approvals during development."""

    def __init__(self) -> None:
        self._records: dict[str, ApprovalRecord] = {}

    def record(self, approval: ApprovalRecord) -> None:
        self._records[approval.quote_id] = approval

    def get(self, quote_id: str) -> ApprovalRecord | None:
        return self._records.get(quote_id)

    def clear(self) -> None:
        self._records.clear()


class DeliveryStore:
    """In-memory idempotency store preventing duplicate deliveries."""

    def __init__(self) -> None:
        self._deliveries: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._deliveries.get(key)

    def put(self, key: str, result: dict[str, Any]) -> None:
        self._deliveries[key] = dict(result)

    def clear(self) -> None:
        self._deliveries.clear()


TRUSTED_APPROVALS = ApprovalRegistry()
DELIVERY_STORE = DeliveryStore()


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mock_whatsapp_provider(recipient_id: str, pdf_path: Path, message_text: str) -> dict[str, Any]:
    return {
        "provider": "mock_whatsapp",
        "simulated": True,
        "message_id": f"MOCK-MSG-{uuid.uuid4().hex[:10].upper()}",
        "recipient_id": recipient_id,
        "attachment": pdf_path.name,
        "preview": message_text[:200],
    }


def _validate_recipient(recipient_id: str) -> str:
    if not isinstance(recipient_id, str) or not recipient_id.strip():
        raise ValueError("recipient_id must be a non-empty string.")
    cleaned = recipient_id.strip()
    if not _RECIPIENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid recipient identifier format: {cleaned!r}.")
    return cleaned


def _resolve_pdf_path(pdf_path: str | Path, allowed_dir: Path | str | None = None) -> Path:
    if not pdf_path or not str(pdf_path).strip():
        raise ValueError("pdf_path is required for quotation delivery.")
    raw = str(pdf_path).strip()
    if "\x00" in raw:
        raise ValueError("Invalid pdf_path.")
    target = Path(raw).resolve()
    if allowed_dir is not None:
        base = Path(allowed_dir).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"PDF path '{target}' escapes allowed directory '{base}'.")
    return target


def send_quotation_message(
    quote_id: str,
    quote_version: int,
    recipient_id: str,
    pdf_path: str | Path,
    message_text: str | None = None,
    *,
    allowed_dir: Path | str | None = None,
    approval_registry: ApprovalRegistry | None = None,
    delivery_store: DeliveryStore | None = None,
    provider: Callable[[str, Path, str], dict[str, Any]] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Deliver an approved quotation PDF via a mock messaging provider by default.

    Trusted approval state is read strictly from `approval_registry`
    (never from LLM-controlled arguments).
    """
    registry = approval_registry if approval_registry is not None else TRUSTED_APPROVALS
    store = delivery_store if delivery_store is not None else DELIVERY_STORE
    send_fn = provider if provider is not None else _mock_whatsapp_provider

    try:
        if not isinstance(quote_id, str) or not quote_id.strip():
            raise ValueError("quote_id must be a non-empty string.")
        qid = quote_id.strip()
        if isinstance(quote_version, bool) or not isinstance(quote_version, int) or quote_version < 1:
            raise ValueError("quote_version must be an integer >= 1.")
        norm_recipient = _validate_recipient(recipient_id)
        resolved_pdf = _resolve_pdf_path(pdf_path, allowed_dir=allowed_dir)
    except ValueError as exc:
        return {
            "status": "error",
            "simulated": True,
            "delivered": False,
            "error": str(exc),
            "message": str(exc),
        }

    if not resolved_pdf.is_file():
        msg = f"Quotation PDF not found at '{resolved_pdf.name}'."
        return {
            "status": "error",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "recipient_id": norm_recipient,
            "error": msg,
            "message": msg,
        }

    # Trusted human approval checks (cannot be bypassed by tool args)
    approval = registry.get(qid)
    if approval is None:
        msg = f"Delivery blocked: quotation '{qid}' has no trusted human approval record."
        return {
            "status": "blocked",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "recipient_id": norm_recipient,
            "error": msg,
            "message": msg,
        }

    if approval.status.strip().lower() != "approved":
        msg = f"Delivery blocked: quotation '{qid}' approval status is '{approval.status}', not 'Approved'."
        return {
            "status": "blocked",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "recipient_id": norm_recipient,
            "error": msg,
            "message": msg,
        }

    if approval.approved_version != quote_version:
        msg = (
            f"Delivery blocked: approved version (v{approval.approved_version}) does not match "
            f"requested version (v{quote_version}) for quotation '{qid}'."
        )
        return {
            "status": "blocked",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "approved_version": approval.approved_version,
            "recipient_id": norm_recipient,
            "error": msg,
            "message": msg,
        }

    if approval.recipient_id.strip() != norm_recipient:
        msg = (
            f"Delivery blocked: recipient '{norm_recipient}' does not match "
            f"authorized recipient for quotation '{qid}'."
        )
        return {
            "status": "blocked",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "recipient_id": norm_recipient,
            "error": msg,
            "message": msg,
        }

    if Path(approval.pdf_path).resolve() != resolved_pdf:
        msg = f"Delivery blocked: PDF path does not match the approved document for quotation '{qid}'."
        return {
            "status": "blocked",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "recipient_id": norm_recipient,
            "error": msg,
            "message": msg,
        }

    if approval.document_sha256:
        actual_hash = compute_sha256(resolved_pdf)
        if actual_hash != approval.document_sha256:
            msg = f"Delivery blocked: PDF content hash mismatch for quotation '{qid}' v{quote_version}."
            return {
                "status": "blocked",
                "simulated": True,
                "delivered": False,
                "quote_id": qid,
                "quote_version": quote_version,
                "recipient_id": norm_recipient,
                "error": msg,
                "message": msg,
            }

    # Idempotency check
    idem_key = idempotency_key or f"{qid}:v{quote_version}:{norm_recipient}:{resolved_pdf.name}"
    existing = store.get(idem_key)
    if existing is not None:
        duplicate_result = dict(existing)
        duplicate_result["status"] = "duplicate_prevented"
        duplicate_result["duplicate"] = True
        duplicate_result["message"] = (
            f"Duplicate delivery prevented for quotation '{qid}' v{quote_version} "
            f"to '{norm_recipient}' (original ref: {existing.get('message_id')})."
        )
        return duplicate_result

    text = message_text or f"Your approved travel quotation {qid} (v{quote_version}) is attached."
    try:
        provider_resp = send_fn(norm_recipient, resolved_pdf, text)
    except Exception:
        return {
            "status": "failed",
            "simulated": True,
            "delivered": False,
            "quote_id": qid,
            "quote_version": quote_version,
            "recipient_id": norm_recipient,
            "error": _SAFE_CREDENTIAL_MSG,
            "message": _SAFE_CREDENTIAL_MSG,
        }

    result = {
        "status": "sent",
        "simulated": bool(provider_resp.get("simulated", True)),
        "delivered": True,
        "duplicate": False,
        "provider": provider_resp.get("provider", "mock_whatsapp"),
        "message_id": provider_resp.get("message_id"),
        "quote_id": qid,
        "quote_version": quote_version,
        "recipient_id": norm_recipient,
        "pdf_path": str(resolved_pdf),
        "approved_by": approval.approved_by,
        "idempotency_key": idem_key,
        "error": None,
        "message": (
            f"(simulated) Quotation '{qid}' v{quote_version} delivered to '{norm_recipient}' "
            f"via {provider_resp.get('provider', 'mock_whatsapp')} (ref: {provider_resp.get('message_id')})."
        ),
    }
    store.put(idem_key, result)
    return result


@tool
def send_message(
    to: str | None = None,
    text: str | None = None,
    quote_id: str | None = None,
    quote_version: int | None = None,
    recipient_id: str | None = None,
    pdf_path: str | None = None,
) -> str:
    """Send an approved quotation PDF (mock delivery) or a demo message.

    Requires trusted human approval before running. Approval cannot be granted
    through tool arguments.
    """
    if quote_id is not None or quote_version is not None or pdf_path is not None:
        result = send_quotation_message(
            quote_id=quote_id or "",
            quote_version=quote_version or 0,
            recipient_id=recipient_id or to or "",
            pdf_path=pdf_path or "",
            message_text=text,
        )
        return json.dumps(result, ensure_ascii=False)

    # Starter compatibility mode for existing demo graph/API tests
    recipient = (to or recipient_id or "").strip()
    body = (text or "").strip()
    return f"(demo) message to {recipient}: {body}"
