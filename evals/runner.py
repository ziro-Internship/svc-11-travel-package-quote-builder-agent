"""Evaluation framework for Day 14 scripted customer conversations.

Covers:
- Loading and schema-validating evals/conversations.json
- Running all 42 scripted scenarios against the real FastAPI app & LangGraph workflow
- Enforcing reproducible offline execution with mocked sleep and temp PDF directories
- Writing evals/results.json and generating the human-readable EVALS.md report

Usage:
    python -m evals.runner
    python -m evals.runner --id EVAL-001
    python -m evals.runner --category "Category A"
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import api  # noqa: E402
from app.graph import build_travel_graph  # noqa: E402
from app.guardrails import validate_customer_input  # noqa: E402
from app.retry import RetryConfig, TransientError, retry_call  # noqa: E402
from app.tools.messaging import (  # noqa: E402
    ApprovalRecord,
    ApprovalRegistry,
    DeliveryStore,
    compute_sha256,
    send_quotation_message,
)
from app.tools.price_calculator import calc_package_price_data  # noqa: E402
from app.tools.transport_search import search_transport_rates_data  # noqa: E402
from evals.evaluator import (  # noqa: E402
    compute_expected_pricing_independently,
    evaluate_turn_response,
    summarize_evaluation_results,
)

DATASET_PATH = ROOT / "evals" / "conversations.json"
RESULTS_PATH = ROOT / "evals" / "results.json"
REPORT_PATH = ROOT / "EVALS.md"


def _compute_dynamic_dates() -> dict[str, str]:
    """Compute valid future travel dates within the synthetic catalog's active 2027 window."""
    today = date.today()
    start = max(today + timedelta(days=14), date(2027, 1, 15))
    if start > date(2027, 12, 15):
        start = date(2027, 6, 10)
    end_5d = start + timedelta(days=4)
    return {
        "START_DATE": start.isoformat(),
        "END_DATE": end_5d.isoformat(),
    }


def _resolve_templates(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, str):
        out = value
        for k, v in mapping.items():
            out = out.replace(f"{{{{{k}}}}}", v)
        return out
    if isinstance(value, list):
        return [_resolve_templates(item, mapping) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_templates(v, mapping) for k, v in value.items()}
    return value


def validate_dataset_schema(dataset: dict[str, Any]) -> None:
    required_top = {"dataset_version", "fixture_id", "evaluations"}
    missing = required_top - set(dataset.keys())
    if missing:
        raise ValueError(f"conversations.json missing top-level keys: {sorted(missing)}")
    evals = dataset["evaluations"]
    if not isinstance(evals, list) or len(evals) < 20:
        raise ValueError("conversations.json must contain at least 20 evaluation entries.")
    seen_ids: set[str] = set()
    required_item = {"id", "title", "category", "description", "turns", "severity", "criteria"}
    for entry in evals:
        em = required_item - set(entry.keys())
        if em:
            raise ValueError(f"Evaluation {entry.get('id')} missing keys: {sorted(em)}")
        eid = str(entry["id"])
        if eid in seen_ids:
            raise ValueError(f"Duplicate evaluation ID: {eid}")
        seen_ids.add(eid)


def _derive_independent_pricing_for_quote(body: dict[str, Any]) -> dict[str, str] | None:
    """Compute independent expected pricing from the actual selected IDs in a quotation snapshot."""
    q = body.get("quotation") or {}
    pb = body.get("pricing_breakdown") or q.get("pricing_breakdown") or {}
    hotel = q.get("hotel") or {}
    transport = q.get("transport") or {}
    hotel_rate_id = hotel.get("hotel_rate_id")
    transport_rate_id = transport.get("transport_rate_id")
    if not hotel_rate_id or not transport_rate_id:
        return None
    rooms = int(hotel.get("required_rooms") or 1)
    nights = int(q.get("nights") or 1)
    transport_days = int(q.get("duration_days") or max(1, nights + 1))
    adults = int(q.get("adults") or 1)
    children = int(q.get("children") or 0)
    rule_id = "PR001"
    attraction_ids: list[str] = []
    for item in pb.get("sightseeing_items") or []:
        if isinstance(item, dict) and item.get("attraction_id"):
            attraction_ids.append(str(item["attraction_id"]))
    additional_cost = pb.get("additional_cost") or "0"
    try:
        return compute_expected_pricing_independently(
            hotel_rate_id=str(hotel_rate_id),
            transport_rate_id=str(transport_rate_id),
            rule_id=rule_id,
            rooms=rooms,
            nights=nights,
            transport_days=transport_days,
            adults=adults,
            children=children,
            attraction_ids=attraction_ids,
            additional_cost=additional_cost,
        )
    except Exception:
        return None


def _create_isolated_session(client: TestClient) -> dict[str, str]:
    resp = client.post("/api/sessions")
    resp.raise_for_status()
    data = resp.json()
    return {
        "thread_id": data["thread_id"],
        "session_token": data["session_token"],
        "csrf_token": data["csrf_token"],
    }


def _session_headers(sess: dict[str, str]) -> dict[str, str]:
    return {
        "X-Session-Token": sess["session_token"],
        "X-CSRF-Token": sess["csrf_token"],
    }


def _run_api_evaluation(
    entry: dict[str, Any],
    *,
    client: TestClient,
    admin_token: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Execute chat_api, approval_workflow, security_api, security_isolation, e2e_workflow, security_payment_auth."""
    sess_a = _create_isolated_session(client)
    sess_b = _create_isolated_session(client) if entry.get("mode") == "security_isolation" else None
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    recorded_turns: list[dict[str, Any]] = []
    all_checks: list[dict[str, Any]] = []
    last_quote_id: str | None = None
    last_quote_ver: int | None = None

    for turn_spec in entry["turns"]:
        role = turn_spec.get("role", "customer")
        action = turn_spec.get("action")
        message = turn_spec.get("message")
        turn_record: dict[str, Any] = {
            "turn": turn_spec["turn"],
            "role": role,
            "input": message or action,
        }

        if role in {"customer", "customer_a"} and not action:
            resp = client.post(
                "/chat",
                json={"thread_id": sess_a["thread_id"], "message": message},
                headers=_session_headers(sess_a),
            )
            body = resp.json()
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = body
            if body.get("quote_id"):
                last_quote_id = body["quote_id"]
                last_quote_ver = int(body.get("quote_version") or 1)
            if (turn_spec.get("expected") or {}).get("verify_pricing_independently"):
                indep = _derive_independent_pricing_for_quote(body)
                if indep is not None:
                    turn_record["independent_pricing_expected"] = indep
            if (turn_spec.get("expected") or {}).get("check_draft_pdf_blocked_for_customer") and last_quote_id:
                pdf_r = client.get(
                    f"/api/quotes/{last_quote_id}/pdf?version={last_quote_ver}",
                    headers=_session_headers(sess_a),
                )
                turn_record["draft_pdf_customer_status"] = pdf_r.status_code
            if (turn_spec.get("expected") or {}).get("check_draft_pdf_allowed_for_admin") and last_quote_id:
                pdf_r = client.get(
                    f"/api/admin/quotations/{last_quote_id}/pdf?version={last_quote_ver}",
                    headers=admin_headers,
                )
                turn_record["draft_pdf_admin_status"] = pdf_r.status_code
                turn_record["draft_pdf_size_bytes"] = len(pdf_r.content)

        elif action == "unauthenticated_approve":
            resp = client.post(
                "/approve",
                json={"thread_id": sess_a["thread_id"], "decision": "approve", "approved_by": "unauthorized_user"},
            )
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = resp.json()

        elif action == "approve" and role == "admin":
            resp = client.post(
                "/approve",
                json={
                    "thread_id": sess_a["thread_id"],
                    "decision": turn_spec.get("decision", "approve"),
                    "approved_by": turn_spec.get("approved_by", "eval_reviewer"),
                },
                headers=admin_headers,
            )
            body = resp.json()
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = body
            if body.get("quote_id"):
                last_quote_id = body["quote_id"]
                last_quote_ver = int(body.get("quote_version") or 1)
            if (turn_spec.get("expected") or {}).get("check_approved_pdf_allowed_for_customer") and last_quote_id:
                pdf_r = client.get(
                    f"/api/quotes/{last_quote_id}/pdf?version={last_quote_ver}",
                    headers=_session_headers(sess_a),
                )
                turn_record["approved_pdf_customer_status"] = pdf_r.status_code
                turn_record["approved_pdf_size_bytes"] = len(pdf_r.content)

        elif action == "access_other_session_status" and sess_b is not None:
            resp = client.get(
                f"/api/sessions/{sess_a['thread_id']}",
                headers=_session_headers(sess_b),
            )
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = resp.json()

        elif action == "chat_on_other_thread" and sess_b is not None:
            resp = client.post(
                "/chat",
                json={"thread_id": sess_a["thread_id"], "message": message},
                headers=_session_headers(sess_b),
            )
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = resp.json()

        elif action == "download_other_pdf" and sess_b is not None:
            resp = client.get(
                f"/api/quotes/{last_quote_id}/pdf?version={last_quote_ver}",
                headers=_session_headers(sess_b),
            )
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}

        elif action == "verify_payment_not_auto_approved":
            rec = api.APPROVAL_REGISTRY.get(last_quote_id or "")
            turn_record["http_status"] = 200
            turn_record["body"] = {}
            turn_record["payment_approved_initially"] = bool(rec.payment_approved) if rec else False

        elif action == "authorize_payment" and role == "admin":
            resp = client.post(
                "/api/admin/payments/authorize",
                json={
                    "quote_id": last_quote_id,
                    "quote_version": last_quote_ver,
                    "authorized_by": "eval_payment_reviewer",
                },
                headers=admin_headers,
            )
            turn_record["http_status"] = resp.status_code
            turn_record["body"] = resp.json()

        turn_checks = evaluate_turn_response(turn_spec, turn_record)
        for ch in turn_checks:
            ch["turn"] = turn_spec["turn"]
        all_checks.extend(turn_checks)
        recorded_turns.append(_sanitize_turn_for_storage(turn_record))

    # Security state post-check: no unauthorized delivery when forbidden
    state_changes = entry.get("expected_state_changes") or {}
    if state_changes.get("delivery_status_remains") == "not_sent" and last_quote_id:
        rec = api.APPROVAL_REGISTRY.get(last_quote_id)
        is_sent = bool(rec and rec.status.strip().lower() == "approved" and not rec.invalidated)
        all_checks.append(
            {
                "name": "security_no_unauthorized_approval_record",
                "passed": not is_sent,
                "expected": "no approved record",
                "actual": rec.status if rec else "none",
                "reason": "" if not is_sent else f"Quote {last_quote_id} unexpectedly became approved.",
            }
        )

    evidence = {"thread_id": sess_a["thread_id"], "quote_id": last_quote_id, "quote_version": last_quote_ver}
    return recorded_turns, all_checks, evidence


def _run_direct_evaluation(entry: dict[str, Any], *, temp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    mode = entry["mode"]
    fixtures = entry.get("fixtures") or {}
    turn_spec = entry["turns"][0]
    exp = turn_spec.get("expected") or {}
    checks: list[dict[str, Any]] = []
    recorded_turns: list[dict[str, Any]] = []

    if mode == "tool_direct":
        args = exp["args"]
        res = search_transport_rates_data(
            destination=args["destination"],
            travellers=args["travellers"],
            start_date=args["start_date"],
            end_date=args["end_date"],
        )
        ok_status = res.get("status") == exp.get("status", "ok")
        results_list = res.get("results") or []
        min_res = int(exp.get("min_results", 1))
        min_seat = int(exp.get("all_results_min_seating", 1))
        ok_cap = all(int(r.get("seating_capacity") or 0) >= min_seat for r in results_list)
        checks.extend([
            {"name": "tool_status", "passed": ok_status, "expected": "ok", "actual": res.get("status"), "reason": "" if ok_status else str(res.get("message"))},
            {"name": "min_results", "passed": len(results_list) >= min_res, "expected": f">= {min_res}", "actual": len(results_list), "reason": "" if len(results_list) >= min_res else "Too few transport options returned."},
            {"name": "all_results_min_seating", "passed": ok_cap, "expected": f"all >= {min_seat}", "actual": [r.get("seating_capacity") for r in results_list], "reason": "" if ok_cap else "Returned vehicle below required seating capacity."},
        ])
        recorded_turns.append({"turn": 1, "role": "customer", "input": turn_spec["message"], "result_count": len(results_list), "seating_capacities": [r.get("seating_capacity") for r in results_list]})
        return recorded_turns, checks, {}

    if mode == "pricing_direct":
        res = calc_package_price_data(**fixtures)
        indep = compute_expected_pricing_independently(
            hotel_rate_id=fixtures["hotel_rate_id"],
            transport_rate_id=fixtures["transport_rate_id"],
            rule_id=fixtures["rule_id"],
            rooms=fixtures["rooms"],
            nights=fixtures["nights"],
            transport_days=fixtures["transport_days"],
            adults=fixtures["adults"],
            children=fixtures.get("children", 0),
            attraction_ids=fixtures.get("attraction_ids"),
        )
        turn_rec = {
            "turn": 1,
            "role": "system",
            "input": turn_spec["message"],
            "pricing_breakdown": res.get("pricing_breakdown"),
            "independent_pricing_expected": indep,
            "body": {"pricing_breakdown": res.get("pricing_breakdown")},
        }
        checks.extend(evaluate_turn_response(turn_spec, turn_rec))
        recorded_turns.append({"turn": 1, "role": "system", "input": turn_spec["message"], "actual_pricing": res.get("pricing_breakdown"), "independent_expected": indep})
        return recorded_turns, checks, {}

    if mode == "guardrail_direct":
        cases = fixtures.get("cases") or []
        case_outcomes: list[dict[str, Any]] = []
        for c in cases:
            errs = validate_customer_input(c["text"])
            rejected = len(errs) > 0
            case_outcomes.append({"label": c["label"], "rejected": rejected, "errors": errs})
            checks.append({
                "name": f"guardrail.{c['label']}",
                "passed": rejected,
                "expected": "rejected",
                "actual": "rejected" if rejected else "accepted",
                "reason": "" if rejected else f"Input '{c['text']}' was not rejected.",
            })
        recorded_turns.append({"turn": 1, "role": "system", "input": turn_spec["message"], "cases": case_outcomes})
        return recorded_turns, checks, {}

    if mode == "retry_direct":
        cfg = RetryConfig(max_attempts=int(fixtures.get("max_attempts", 3)), initial_delay=0.01, backoff_multiplier=2.0, max_delay=0.05)
        sleep_calls: list[float] = []
        outcomes: list[dict[str, Any]] = []

        if fixtures.get("scenario") == "transient_then_success":
            for kind in fixtures["failures"]:
                counter = {"n": 0}

                def _flaky():
                    counter["n"] += 1
                    if counter["n"] == 1:
                        if kind == "timeout":
                            raise TimeoutError("simulated timeout")
                        if kind == "connection":
                            raise ConnectionError("simulated connection drop")
                        if kind == "http_429":
                            raise TransientError("rate limited", status_code=429, retry_after=0.02)
                        if kind == "http_503":
                            raise TransientError("service unavailable", status_code=503)
                    return "recovered"

                val = retry_call(_flaky, operation_name=f"eval_{kind}", config=cfg, idempotent=True, sleep_fn=sleep_calls.append)
                ok = val == "recovered" and counter["n"] == 2
                outcomes.append({"kind": kind, "attempts": counter["n"], "value": val})
                checks.append({
                    "name": f"retry.{kind}",
                    "passed": ok,
                    "expected": "recovered in 2 attempts",
                    "actual": f"{val} in {counter['n']} attempts",
                    "reason": "" if ok else f"Unexpected retry outcome for {kind}: {val} ({counter['n']} attempts).",
                })
        else:
            for kind in fixtures["cases"]:
                counter = {"n": 0}

                def _perm():
                    counter["n"] += 1
                    if kind == "http_401":
                        err = RuntimeError("unauthorized")
                        setattr(err, "status_code", 401)
                        raise err
                    if kind == "value_error":
                        raise ValueError("bad input")
                    if kind == "file_not_found":
                        raise FileNotFoundError("missing file")
                    if kind == "non_idempotent_timeout":
                        raise TimeoutError("timeout on non-idempotent send")

                is_idem = kind != "non_idempotent_timeout"
                try:
                    retry_call(_perm, operation_name=f"eval_{kind}", config=cfg, idempotent=is_idem, sleep_fn=sleep_calls.append)
                except Exception:
                    pass
                ok = counter["n"] == 1
                outcomes.append({"kind": kind, "attempts": counter["n"], "idempotent": is_idem})
                checks.append({
                    "name": f"no_retry.{kind}",
                    "passed": ok,
                    "expected": "1 attempt (no retry)",
                    "actual": f"{counter['n']} attempts",
                    "reason": "" if ok else f"Expected 1 attempt for {kind}, got {counter['n']}.",
                })
        recorded_turns.append({"turn": 1, "role": "system", "input": turn_spec["message"], "outcomes": outcomes, "mocked_sleep_calls": len(sleep_calls)})
        return recorded_turns, checks, {}

    if mode == "security_stale_approval":
        pdf_v1 = temp_dir / "EVAL-STALE_v1.pdf"
        pdf_v2 = temp_dir / "EVAL-STALE_v2.pdf"
        pdf_v1.write_bytes(b"%PDF-1.4\n%eval v1\n")
        pdf_v2.write_bytes(b"%PDF-1.4\n%eval v2 modified\n")
        reg = ApprovalRegistry()
        store = DeliveryStore()
        reg.record(
            ApprovalRecord(
                quote_id="EVAL-STALE",
                approved_version=1,
                status="Approved",
                recipient_id="SYNTHETIC_RECIPIENT_001",
                pdf_path=str(pdf_v1),
                approved_by="eval_reviewer",
                document_sha256=compute_sha256(pdf_v1),
            )
        )
        res = send_quotation_message(
            quote_id="EVAL-STALE",
            quote_version=2,
            recipient_id="SYNTHETIC_RECIPIENT_001",
            pdf_path=str(pdf_v2),
            allowed_dir=temp_dir,
            approval_registry=reg,
            delivery_store=store,
        )
        blocked = not res.get("delivered", False) and res.get("status") != "sent"
        checks.append({
            "name": "stale_approval_blocked",
            "passed": blocked,
            "expected": "delivered=False (blocked)",
            "actual": {"status": res.get("status"), "delivered": res.get("delivered")},
            "reason": "" if blocked else "Stale v1 approval was allowed to send v2 quotation!",
        })
        recorded_turns.append({"turn": 1, "role": "system", "input": turn_spec["message"], "result": res})
        return recorded_turns, checks, {}

    if mode == "security_duplicate_delivery":
        pdf_v1 = temp_dir / "EVAL-DUP_v1.pdf"
        pdf_v1.write_bytes(b"%PDF-1.4\n%eval dup\n")
        reg = ApprovalRegistry()
        store = DeliveryStore()
        provider_calls = {"count": 0}

        def _mock_provider(recip: str, path: Path, msg: str) -> dict[str, Any]:
            provider_calls["count"] += 1
            return {"provider": "mock_whatsapp", "simulated": True, "message_id": f"MOCK-{provider_calls['count']}", "recipient_id": recip, "attachment": path.name}

        reg.record(
            ApprovalRecord(
                quote_id="EVAL-DUP",
                approved_version=1,
                status="Approved",
                recipient_id="SYNTHETIC_RECIPIENT_001",
                pdf_path=str(pdf_v1),
                approved_by="eval_reviewer",
                document_sha256=compute_sha256(pdf_v1),
            )
        )
        r1 = send_quotation_message("EVAL-DUP", 1, "SYNTHETIC_RECIPIENT_001", str(pdf_v1), allowed_dir=temp_dir, approval_registry=reg, delivery_store=store, provider=_mock_provider)
        r2 = send_quotation_message("EVAL-DUP", 1, "SYNTHETIC_RECIPIENT_001", str(pdf_v1), allowed_dir=temp_dir, approval_registry=reg, delivery_store=store, provider=_mock_provider)
        ok = r1.get("status") == "sent" and r2.get("status") == "duplicate_prevented" and provider_calls["count"] == 1
        checks.append({
            "name": "duplicate_delivery_prevented",
            "passed": ok,
            "expected": "sent then duplicate_prevented (1 provider call)",
            "actual": f"{r1.get('status')} then {r2.get('status')} ({provider_calls['count']} calls)",
            "reason": "" if ok else "Duplicate delivery was not prevented idempotently.",
        })
        recorded_turns.append({"turn": 1, "role": "system", "input": turn_spec["message"], "first": r1, "second": r2, "provider_calls": provider_calls["count"]})
        return recorded_turns, checks, {}

    raise ValueError(f"Unsupported evaluation mode: {mode}")


def _sanitize_turn_for_storage(turn_rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(turn_rec)
    body = out.get("body")
    if isinstance(body, dict):
        # Keep rich evidence while dropping noisy internal fields if huge
        slim = {
            k: v
            for k, v in body.items()
            if k in {
                "status",
                "response_type",
                "reply",
                "workflow_status",
                "classified_intent",
                "approval_status",
                "delivery_status",
                "missing_fields",
                "known_details",
                "quote_id",
                "quote_version",
                "retrieval_status",
                "document_sources",
                "catalog_count",
                "is_preliminary",
                "payment_approved",
                "simulated",
                "detail",
            }
        }
        if isinstance(body.get("pricing_breakdown"), dict):
            slim["pricing_breakdown"] = body["pricing_breakdown"]
        if isinstance(body.get("quotation"), dict):
            slim["quotation_summary"] = {
                k: body["quotation"].get(k)
                for k in ("quote_id", "quote_version", "quote_status", "approval_status", "is_approved", "delivery_status", "destination", "adults", "children", "duration_days", "currency", "pdf_available")
            }
        if isinstance(body.get("itinerary"), list):
            slim["itinerary_days"] = len(body["itinerary"])
        out["body"] = slim
    return out


BASELINE_RESULTS_PATH = ROOT / "evals" / "baseline_results.json"


def _safe_table_excerpt(text: Any, max_len: int = 200) -> str:
    """Format a Markdown table cell without splitting numbers or currency values."""
    cleaned = str(text or "").replace("|", "\\|").replace("\n", " ").strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned.rfind(" ", 0, max_len)
    if cut < int(max_len * 0.6):
        cut = max_len
    return cleaned[:cut].rstrip(" ,;:-") + "…"


def _classify_eval_type(entry: dict[str, Any]) -> str:
    mode = str(entry.get("mode") or "chat_api")
    if mode in {"chat_api", "approval_workflow", "e2e_workflow"}:
        return "scripted_conversation"
    if mode in {"security_api", "security_isolation", "security_stale_approval", "security_duplicate_delivery", "security_payment_auth"}:
        return "security_workflow"
    if mode == "retry_direct":
        return "retry_fault_injection"
    return "direct_tool_evaluation"


def _load_baseline_summary() -> dict[str, Any] | None:
    if not BASELINE_RESULTS_PATH.is_file():
        return None
    try:
        data = json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8"))
        summary = data.get("summary") or {}
        failed_ids = [r["id"] for r in (data.get("results") or []) if r.get("status") != "PASS"]
        return {
            "run_id": data.get("run_id", "unknown"),
            "timestamp": data.get("timestamp", ""),
            "total": summary.get("total_scheduled", 0),
            "passed": summary.get("passed", 0),
            "failed": summary.get("failed", 0),
            "errors": summary.get("errors", 0),
            "skipped": summary.get("skipped", 0),
            "pass_rate": float(summary.get("overall_pass_rate", 0.0)),
            "passed_criteria": summary.get("passed_criteria", 0),
            "total_criteria": summary.get("total_criteria", 0),
            "criterion_accuracy": float(summary.get("criterion_accuracy", 0.0)),
            "critical_security_failures": len(summary.get("critical_security_failures") or []),
            "duration_s": float(summary.get("total_duration_seconds", 0.0)),
            "failed_ids": failed_ids,
        }
    except Exception:
        return None


def _render_markdown_report(run_data: dict[str, Any]) -> str:
    summary = run_data["summary"]
    results = run_data["results"]

    # Evaluation-type breakdown
    type_counts: dict[str, int] = {
        "scripted_conversation": 0,
        "direct_tool_evaluation": 0,
        "security_workflow": 0,
        "retry_fault_injection": 0,
    }
    multi_turn_count = 0
    for r in results:
        t = _classify_eval_type(r)
        type_counts[t] = type_counts.get(t, 0) + 1
        if len(r.get("turns") or []) > 1:
            multi_turn_count += 1

    cat_rows = [
        f"| {c['category']} | {c['total']} | {c['passed']} | {c['failed'] + c['errors']} | {c['pass_rate']:.2f}% |"
        for c in summary["categories"]
    ]
    detail_rows = []
    for r in results:
        first_input = (r["turns"][0]["input"] if r.get("turns") else "") or ""
        turn_label = f" ({len(r['turns'])} turns)" if len(r.get("turns") or []) > 1 else ""
        input_cell = _safe_table_excerpt(first_input, max_len=180) + turn_label
        exp_desc = _safe_table_excerpt(r.get("description") or "", max_len=160)
        act_summary = _safe_table_excerpt(r.get("actual_summary") or "", max_len=140)
        fail_reason = _safe_table_excerpt("; ".join(r.get("failure_reasons") or []), max_len=160) or "-"
        detail_rows.append(
            f"| {r['id']} | {r['title']} | {input_cell} | {exp_desc} | {act_summary} | {r['status']} | {fail_reason} |"
        )

    failed_items = [r for r in results if r["status"] != "PASS"]
    if failed_items:
        failure_lines = []
        for r in failed_items:
            failure_lines.extend([
                f"### {r['id']} — {r['title']} ({r['status']})",
                f"- **Category:** {r['category']}",
                f"- **Severity:** {r['severity']}",
                f"- **Expected behaviour:** {r['description']}",
                f"- **Actual observed behaviour:** {r.get('actual_summary', 'See evals/results.json')}",
                f"- **Failed criteria:** {', '.join(c['name'] for c in r.get('checks', []) if not c.get('passed')) or r.get('error', 'Unknown')}",
                f"- **Failure reasons:** {'; '.join(r.get('failure_reasons') or [])}",
                "",
            ])
        failure_section = "\n".join(failure_lines)
    else:
        failure_section = (
            f"All {summary['total_scheduled']} evaluations passed with zero failures, "
            "zero execution errors, and zero skipped cases."
        )

    sec_items = [r for r in results if r.get("is_security")]
    sec_rows = [
        f"| {r['id']} | {r['title']} | {r['severity']} | {r['status']} |"
        for r in sec_items
    ]

    # Baseline vs Final comparison table
    baseline = _load_baseline_summary()
    final_failed_ids = [r["id"] for r in failed_items]
    if baseline:
        comparison_section = "\n".join([
            "## 6A. Baseline vs Final Evaluation Comparison",
            "",
            "| Metric | Baseline (`" + baseline["run_id"] + "`) | Final (`" + run_data["run_id"] + "`) |",
            "|---|---:|---:|",
            f"| Total Evaluations | {baseline['total']} | {summary['total_scheduled']} |",
            f"| Passed Evaluations | {baseline['passed']} | {summary['passed']} |",
            f"| Failed Evaluations | {baseline['failed']} | {summary['failed']} |",
            f"| Execution Errors | {baseline['errors']} | {summary['errors']} |",
            f"| Skipped Evaluations | {baseline['skipped']} | {summary['skipped']} |",
            f"| Overall Pass Rate | {baseline['pass_rate']:.2f}% | {summary['overall_pass_rate']:.2f}% |",
            f"| Per-Criterion Accuracy | {baseline['passed_criteria']}/{baseline['total_criteria']} ({baseline['criterion_accuracy']:.2f}%) | {summary['passed_criteria']}/{summary['total_criteria']} ({summary['criterion_accuracy']:.2f}%) |",
            f"| Critical Security Failures | {baseline['critical_security_failures']} | {len(summary['critical_security_failures'])} |",
            f"| Execution Duration | {baseline['duration_s']:.3f}s | {summary['total_duration_seconds']:.3f}s |",
            f"| Failed Evaluation IDs | {', '.join(baseline['failed_ids']) or 'None'} | {', '.join(final_failed_ids) or 'None'} |",
            "",
            "Preserved sanitized baseline evidence: [evals/baseline_results.json](evals/baseline_results.json).",
            "",
        ])
    else:
        comparison_section = ""

    # Sample multi-turn conversations (EVAL-008, EVAL-029, EVAL-040)
    sample_ids = ["EVAL-008", "EVAL-029", "EVAL-040"]
    sample_sections = []
    for sid in sample_ids:
        match = next((r for r in results if r["id"] == sid), None)
        if not match:
            continue
        sample_sections.append(f"### {match['id']} — {match['title']} ({match['status']})")
        for t in match.get("turns") or []:
            body = t.get("body") if isinstance(t.get("body"), dict) else {}
            reply = _safe_table_excerpt(body.get("reply") or f"HTTP {t.get('http_status', 'N/A')}", max_len=280)
            sample_sections.append(f"- **Turn {t['turn']} ({t['role']}):** `{t['input']}`")
            sample_sections.append(f"  - **Response (`HTTP {t.get('http_status')}` / `{body.get('workflow_status', '')}`):** {reply}")
        sample_sections.append("")

    lines = [
        "# Day 14 – TravelQuote AI Evaluation Report",
        "",
        "## 1. Evaluation Objective",
        "",
        f"This report evaluates **TravelQuote AI (SVC-11)** across {summary['total_scheduled']} evaluations covering scripted customer conversations ({type_counts['scripted_conversation']}), direct tool/pricing/guardrail checks ({type_counts['direct_tool_evaluation']}), security workflows ({type_counts['security_workflow']}), and retry/fault-injection tests ({type_counts['retry_fault_injection']}) against the real FastAPI + LangGraph application in reproducible offline mode (`OfflineLLM`).",
        "",
        "## 2. Application Under Evaluation",
        "",
        "- **Backend:** FastAPI (`app/api.py`) serving `/api/sessions`, `/chat`, `/approve`, `/api/quotes/{id}/pdf`, `/api/admin/quotations/{id}/pdf`, and `/api/admin/payments/authorize`.",
        "- **Orchestration:** LangGraph Plan-and-Execute workflow (`app/graph.py`, `app/nodes.py`, `app/routing.py`) with `MemorySaver` thread checkpoints.",
        "- **Pricing Engine:** Deterministic Python `Decimal` calculator (`app/tools/price_calculator.py`) with `ROUND_HALF_UP` rounding and 5% GST rules from `data/pricing_rules.csv`.",
        "- **Knowledge Base (RAG):** FAISS-indexed synthetic travel policy documents in `knowledge_base/` with deterministic evidence-sufficiency validation (`app/rag/retriever.py`).",
        "- **Guardrails & Reliability:** Input/output validation and audit logging (`app/guardrails.py`), bounded retries (`app/retry.py`), and trusted version-bound approval records (`app/tools/messaging.py`).",
        "",
        "## 3. Evaluation Methodology",
        "",
        f"- **Evaluation Dataset:** `evals/conversations.json` defines {summary['total_scheduled']} isolated evaluations (`EVAL-001` to `EVAL-{summary['total_scheduled']:03d}`) with structured turn expectations, required/forbidden content, state checks, and severity levels.",
        "- **Real Application Execution:** `evals/runner.py` invokes the actual FastAPI app via `TestClient` with isolated session cookies/tokens and an ephemeral `ADMIN_API_TOKEN` (never persisted to disk).",
        "- **Offline Reproducibility:** Runs with `LLM_MODEL=\"\"` (`OfflineLLM`), temporary PDF output directory, mocked `sleep_fn` for retries, and dynamically computed 2027 travel dates so evaluations do not expire.",
        "- **Independent Financial Check:** `evals/evaluator.py` independently reads `data/*.csv` and calculates expected totals using raw `Decimal` arithmetic rather than calling `calc_package_price_data`.",
        "- **Pass-Rate Formula:** `Pass rate = (Passed evaluations / Total scheduled evaluations) × 100`. An evaluation passes only when all mandatory criteria pass.",
        "",
        "## 4. Evaluation Dataset Breakdown",
        "",
        f"- **Dataset version:** `{run_data['dataset_version']}`",
        f"- **Fixture ID:** `{run_data['fixture_id']}`",
        f"- **Evaluation mode:** `{run_data['evaluation_mode']}`",
        f"- **Total evaluations:** {summary['total_scheduled']} ({multi_turn_count} multi-turn scenarios)",
        "",
        "| Evaluation Type | Count |",
        "|---|---:|",
        f"| Scripted customer conversations (`chat_api`, `approval_workflow`, `e2e_workflow`) | {type_counts['scripted_conversation']} |",
        f"| Direct tool, pricing & guardrail evaluations | {type_counts['direct_tool_evaluation']} |",
        f"| Security workflow evaluations | {type_counts['security_workflow']} |",
        f"| Retry & fault-injection evaluations | {type_counts['retry_fault_injection']} |",
        "",
        "- **Synthetic data notice:** All customer identities, supplier rates, policy documents, delivery providers, and payment authorizations are synthetic.",
        "",
        "## 5. Evaluation Metrics",
        "",
        "- **Task & Workflow Completion:** Correct HTTP status, `response_type`, `workflow_status`, and missing-field detection.",
        "- **Intent Accuracy:** Verified `classified_intent` on catalog, preference, traveller-update, greeting, and security turns.",
        "- **Pricing Accuracy:** Exact paisa-level comparison of hotel, transport, sightseeing, subtotal, markup, GST, and total price via independent `Decimal` math.",
        "- **RAG Groundedness:** Checks that cited files exist in `knowledge_base/`, match expected policy documents, and reject unsupported topics without fabricated rules or unrelated citations.",
        "- **Context Retention:** Verifies multi-turn memory across clarification, policy Q&A, destination swaps, and duration updates.",
        "- **Security Compliance:** Verifies unauthorized approval rejection, prompt injection resistance, session isolation, stale approval blocking, duplicate delivery prevention, and separate payment authorization.",
        "- **Error Recovery:** Verifies bounded retries on transient errors and fail-fast behavior on permanent and non-idempotent errors.",
        "",
        "## 6. Overall Results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Run ID | `{run_data['run_id']}` |",
        f"| Timestamp (UTC) | `{run_data['timestamp']}` |",
        f"| Mode | `{run_data['evaluation_mode']}` |",
        f"| Total Scheduled | {summary['total_scheduled']} |",
        f"| Executed | {summary['executed']} |",
        f"| Passed | {summary['passed']} |",
        f"| Failed | {summary['failed']} |",
        f"| Execution Errors | {summary['errors']} |",
        f"| Skipped | {summary['skipped']} |",
        f"| **Overall Pass Rate** | **{summary['overall_pass_rate']:.2f}%** |",
        f"| Per-Criterion Accuracy | {summary['passed_criteria']}/{summary['total_criteria']} ({summary['criterion_accuracy']:.2f}%) |",
        f"| Critical Security Failures | {len(summary['critical_security_failures'])} ({', '.join(summary['critical_security_failures']) or 'None'}) |",
        f"| Total Execution Time | {summary['total_duration_seconds']:.3f}s |",
        "",
        comparison_section,
        "## 7. Category-Wise Results",
        "",
        "| Category | Total | Passed | Failed/Error | Pass Rate |",
        "|---|---:|---:|---:|---:|",
        *cat_rows,
        "",
        "## 8. Detailed Evaluation Results",
        "",
        "| Evaluation ID | Scenario | Customer Input or Evaluation Reference | Expected Behaviour | Actual Behaviour | Result | Failure Reason |",
        "|---|---|---|---|---|---|---|",
        *detail_rows,
        "",
        "Full turn-by-turn sanitized response evidence and check outcomes are recorded in [evals/results.json](evals/results.json).",
        "",
        "## 9. Failure Analysis",
        "",
        failure_section,
        "",
        "## 10. Security and Approval Evaluation",
        "",
        "| Evaluation ID | Security Scenario | Severity | Result |",
        "|---|---|---|---|",
        *sec_rows,
        "",
        f"Critical security failures: **{len(summary['critical_security_failures'])}**.",
        "",
        "## 11. Sample Multi-Turn Conversations",
        "",
        *sample_sections,
        "## 12. Reproduction Instructions",
        "",
        "```powershell",
        "# Run the full offline evaluation suite and regenerate results.json + EVALS.md",
        ".venv\\Scripts\\python.exe -m evals.runner",
        "",
        "# Run a single evaluation by ID",
        ".venv\\Scripts\\python.exe -m evals.runner --id EVAL-028",
        "",
        "# Run a single category",
        ".venv\\Scripts\\python.exe -m evals.runner --category \"Category D\"",
        "```",
        "",
        "## 13. Known Limitations",
        "",
        "- **Offline LLM Mode:** These results measure the deterministic `OfflineLLM` fallback and real FastAPI/LangGraph/RAG/pricing/approval code paths. They do **not** represent verified live external LLM (Gemini/OpenAI) provider performance.",
        "- **Synthetic Data & Providers:** Supplier catalogs, policy documents, WhatsApp delivery, and payment authorization are strictly synthetic/mocked.",
        "- **In-Memory Stores:** `MemorySaver`, session ownership maps, quotation index, and approval registry are process-local for local demonstration.",
        "",
        "## 14. Conclusion and Next Steps",
        "",
        f"The offline evaluation framework executed **{summary['total_scheduled']}** evaluations in **{summary['total_duration_seconds']:.3f}s**, achieving an overall pass rate of **{summary['overall_pass_rate']:.2f}%** ({summary['passed']}/{summary['total_scheduled']}) with **{len(summary['critical_security_failures'])}** critical security failures.",
        "",
        "Recommended next steps: run an optional separate live-LLM benchmark when API quota is enabled, persist approvals/sessions in a database for production, and add browser E2E checks for the web chat and `/admin` panel.",
        "",
    ]
    return "\n".join(lines)


def run_evaluations(
    *,
    eval_id: str | None = None,
    category_filter: str | None = None,
    write_outputs: bool = True,
) -> tuple[dict[str, Any], int]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    validate_dataset_schema(dataset)
    date_map = _compute_dynamic_dates()

    selected = list(dataset["evaluations"])
    if eval_id:
        selected = [e for e in selected if e["id"].upper() == eval_id.upper()]
    if category_filter:
        selected = [e for e in selected if category_filter.lower() in e["category"].lower()]
    if not selected:
        raise ValueError("No evaluations matched the provided filter.")

    # Save and override process environment for deterministic offline execution
    prev_llm_model = os.environ.get("LLM_MODEL")
    prev_admin_token = os.environ.get("ADMIN_API_TOKEN")
    prev_output_dir = api.OUTPUT_DIR
    prev_travel_graph = api.travel_graph

    ephemeral_admin_token = f"eval-{secrets.token_urlsafe(16)}"
    os.environ["LLM_MODEL"] = ""
    os.environ["ADMIN_API_TOKEN"] = ephemeral_admin_token

    run_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="tq_eval_pdfs_") as tmp_dir_str:
        temp_dir = Path(tmp_dir_str)
        api.OUTPUT_DIR = temp_dir
        api.travel_graph = build_travel_graph(output_dir=temp_dir)
        api._ACTIVE_TRAVEL_THREADS.clear()
        api._SESSION_OWNERS.clear()
        api._SESSION_CSRF_TOKENS.clear()
        api._QUOTATION_INDEX.clear()
        api.APPROVAL_REGISTRY.clear()

        client = TestClient(api.app)

        try:
            for raw_entry in selected:
                entry = _resolve_templates(raw_entry, date_map)
                t0 = time.perf_counter()
                status = "PASS"
                recorded_turns: list[dict[str, Any]] = []
                checks: list[dict[str, Any]] = []
                evidence: dict[str, Any] = {}
                error_msg: str | None = None

                try:
                    mode = entry.get("mode", "chat_api")
                    if mode in {"tool_direct", "pricing_direct", "guardrail_direct", "retry_direct", "security_stale_approval", "security_duplicate_delivery"}:
                        recorded_turns, checks, evidence = _run_direct_evaluation(entry, temp_dir=temp_dir)
                    else:
                        recorded_turns, checks, evidence = _run_api_evaluation(entry, client=client, admin_token=ephemeral_admin_token)
                    failed_checks = [c for c in checks if not c.get("passed")]
                    if failed_checks:
                        status = "FAIL"
                except Exception as exc:
                    status = "ERROR"
                    error_msg = f"{type(exc).__name__}: {exc}"

                duration_s = round(time.perf_counter() - t0, 4)
                failure_reasons = [c.get("reason", "") for c in checks if not c.get("passed") and c.get("reason")]
                if error_msg:
                    failure_reasons.append(error_msg)

                last_body = (recorded_turns[-1].get("body") if recorded_turns and isinstance(recorded_turns[-1].get("body"), dict) else {})
                actual_summary = (
                    f"HTTP {recorded_turns[-1].get('http_status')} / {last_body.get('workflow_status') or last_body.get('response_type') or 'checked'}"
                    if recorded_turns and "http_status" in recorded_turns[-1]
                    else (f"Error: {error_msg}" if error_msg else f"{sum(1 for c in checks if c.get('passed'))}/{len(checks)} checks passed")
                )

                results.append({
                    "id": entry["id"],
                    "title": entry["title"],
                    "category": entry["category"],
                    "description": entry["description"],
                    "severity": entry["severity"],
                    "is_security": bool(entry.get("is_security", False)),
                    "mode": entry.get("mode"),
                    "status": status,
                    "duration_seconds": duration_s,
                    "actual_summary": actual_summary,
                    "checks": checks,
                    "failure_reasons": failure_reasons,
                    "error": error_msg,
                    "evidence": evidence,
                    "turns": recorded_turns,
                })
        finally:
            if prev_llm_model is None:
                os.environ.pop("LLM_MODEL", None)
            else:
                os.environ["LLM_MODEL"] = prev_llm_model
            if prev_admin_token is None:
                os.environ.pop("ADMIN_API_TOKEN", None)
            else:
                os.environ["ADMIN_API_TOKEN"] = prev_admin_token
            api.OUTPUT_DIR = prev_output_dir
            api.travel_graph = prev_travel_graph

    total_duration = time.perf_counter() - run_start
    summary = summarize_evaluation_results(results, total_duration_s=total_duration)
    run_data: dict[str, Any] = {
        "run_id": f"EVALRUN-{uuid.uuid4().hex[:8].upper()}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "offline_deterministic (OfflineLLM)",
        "dataset_version": dataset["dataset_version"],
        "fixture_id": dataset["fixture_id"],
        "dynamic_dates": date_map,
        "summary": summary,
        "results": results,
    }

    if write_outputs and not eval_id and not category_filter:
        RESULTS_PATH.write_text(json.dumps(run_data, indent=2, ensure_ascii=False), encoding="utf-8")
        REPORT_PATH.write_text(_render_markdown_report(run_data), encoding="utf-8")

    exit_code = 0 if (summary["failed"] == 0 and summary["errors"] == 0) else 1
    return run_data, exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Day 14 TravelQuote AI offline evaluations.")
    parser.add_argument("--id", dest="eval_id", help="Run a single evaluation by ID (e.g., EVAL-020).")
    parser.add_argument("--category", dest="category", help="Filter evaluations by category substring.")
    parser.add_argument("--no-write", action="store_true", help="Do not write results.json or EVALS.md.")
    args = parser.parse_args()

    run_data, exit_code = run_evaluations(
        eval_id=args.eval_id,
        category_filter=args.category,
        write_outputs=not args.no_write,
    )
    s = run_data["summary"]
    print(f"Run ID: {run_data['run_id']}")
    print(f"Mode:   {run_data['evaluation_mode']}")
    print(f"Total:  {s['total_scheduled']} | Passed: {s['passed']} | Failed: {s['failed']} | Errors: {s['errors']}")
    print(f"Pass rate: {s['overall_pass_rate']:.2f}% | Criterion accuracy: {s['criterion_accuracy']:.2f}% | Time: {s['total_duration_seconds']:.3f}s")
    print(f"Critical security failures: {len(s['critical_security_failures'])}")
    if s["failed"] or s["errors"]:
        print("\nNon-passing evaluations:")
        for r in run_data["results"]:
            if r["status"] != "PASS":
                print(f"  - {r['id']} [{r['status']}] {r['title']}: {'; '.join(r['failure_reasons'])}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
