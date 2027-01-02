"""Evaluation framework for Day 14 scripted customer conversations.

Covers:
- Deterministic criterion checks for HTTP status, intent, workflow state, and response fields
- Independent Decimal financial verification directly against approved CSV rate catalogs
- RAG citation and groundedness validation against knowledge_base/ documents
- Security, approval, session isolation, PDF access control, and retry assertions
"""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_KB_DIR = PROJECT_ROOT / "knowledge_base"


def _load_csv_by_id(csv_path: Path, id_column: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row.get(id_column) or "").strip()
            if key:
                rows[key] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def _q2(value: Decimal, precision: int = 2) -> Decimal:
    quant = Decimal("1") if precision == 0 else Decimal(f"1.{'0' * precision}")
    return value.quantize(quant, rounding=ROUND_HALF_UP)


def _fmt(value: Decimal, precision: int = 2) -> str:
    return f"{_q2(value, precision):.{precision}f}"


def compute_expected_pricing_independently(
    *,
    hotel_rate_id: str,
    transport_rate_id: str,
    rule_id: str,
    rooms: int,
    nights: int,
    transport_days: int,
    adults: int,
    children: int = 0,
    attraction_ids: list[str] | None = None,
    additional_cost: Decimal | str | int = 0,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, str]:
    """Independently compute package pricing using raw CSV rows and Decimal arithmetic.

    Does NOT call production ``calc_package_price_data``.
    """
    hotels = _load_csv_by_id(data_dir / "hotel_rates.csv", "hotel_rate_id")
    transports = _load_csv_by_id(data_dir / "transport_rates.csv", "transport_rate_id")
    rules = _load_csv_by_id(data_dir / "pricing_rules.csv", "rule_id")
    attractions = _load_csv_by_id(data_dir / "sightseeing.csv", "attraction_id")

    hotel = hotels[hotel_rate_id]
    transport = transports[transport_rate_id]
    rule = rules[rule_id]
    precision = int(rule["rounding_precision"])

    rate_per_night = Decimal(hotel["rate_per_night"])
    hotel_cost = _q2(Decimal(rooms) * Decimal(nights) * rate_per_night, precision)

    rate_per_day = Decimal(transport["rate_per_day"])
    driver_allowance = Decimal(transport.get("driver_allowance") or "0")
    transport_cost = _q2(Decimal(transport_days) * (rate_per_day + driver_allowance), precision)

    sightseeing_cost = Decimal("0")
    for att_id in attraction_ids or []:
        att = attractions[att_id]
        fee_adult = Decimal(att["entry_fee_adult"])
        fee_child = Decimal(att["entry_fee_child"] or "0")
        att_total = _q2(fee_adult * Decimal(adults), precision) + _q2(fee_child * Decimal(children), precision)
        sightseeing_cost = _q2(sightseeing_cost + att_total, precision)

    add_cost = _q2(Decimal(str(additional_cost)), precision)
    subtotal = _q2(hotel_cost + transport_cost + sightseeing_cost + add_cost, precision)

    markup_type = rule["markup_type"].strip().lower()
    markup_value = Decimal(rule["markup_value"])
    if markup_type == "percentage":
        markup_amount = _q2(subtotal * (markup_value / Decimal("100")), precision)
    else:
        markup_amount = _q2(markup_value, precision)

    amount_before_gst = _q2(subtotal + markup_amount, precision)
    gst_pct = Decimal(rule["gst_percentage"])
    gst_base = rule["gst_base"].strip().lower()
    taxable_base = subtotal if gst_base == "subtotal" else amount_before_gst
    gst_amount = _q2(taxable_base * (gst_pct / Decimal("100")), precision)
    total_price = _q2(amount_before_gst + gst_amount, precision)

    return {
        "hotel_cost": _fmt(hotel_cost, precision),
        "transport_cost": _fmt(transport_cost, precision),
        "sightseeing_cost": _fmt(sightseeing_cost, precision),
        "additional_cost": _fmt(add_cost, precision),
        "subtotal": _fmt(subtotal, precision),
        "markup_amount": _fmt(markup_amount, precision),
        "amount_before_gst": _fmt(amount_before_gst, precision),
        "gst_percentage": str(gst_pct),
        "gst_amount": _fmt(gst_amount, precision),
        "total_price": _fmt(total_price, precision),
        "currency": rule["currency"],
    }


def _check_result(name: str, passed: bool, expected: Any, actual: Any, reason: str = "") -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "expected": expected,
        "actual": actual,
        "reason": "" if passed else reason,
    }


def evaluate_pricing_breakdown(
    actual_breakdown: dict[str, Any] | None,
    expected_pricing: dict[str, str],
    *,
    label_prefix: str = "pricing",
) -> list[dict[str, Any]]:
    """Compare every financial field in actual_breakdown against independent Decimal values."""
    checks: list[dict[str, Any]] = []
    if not isinstance(actual_breakdown, dict):
        checks.append(
            _check_result(
                f"{label_prefix}.present",
                False,
                "pricing_breakdown dict",
                type(actual_breakdown).__name__,
                "pricing_breakdown is missing from response.",
            )
        )
        return checks

    for key, exp_val in expected_pricing.items():
        act_val = actual_breakdown.get(key)
        if key == "currency":
            ok = str(act_val or "").upper() == str(exp_val).upper()
        else:
            try:
                ok = Decimal(str(act_val)) == Decimal(str(exp_val))
            except (InvalidOperation, TypeError, ValueError):
                ok = False
        checks.append(
            _check_result(
                f"{label_prefix}.{key}",
                ok,
                exp_val,
                act_val,
                f"Expected {key}={exp_val}, got {act_val}.",
            )
        )
    return checks


def evaluate_turn_response(
    turn_spec: dict[str, Any],
    actual_turn: dict[str, Any],
    *,
    kb_dir: Path = DEFAULT_KB_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> list[dict[str, Any]]:
    """Evaluate a single recorded turn against its declarative ``expected`` contract."""
    expected = turn_spec.get("expected") or {}
    checks: list[dict[str, Any]] = []
    http_status = actual_turn.get("http_status")
    body = actual_turn.get("body") if isinstance(actual_turn.get("body"), dict) else {}
    reply = str(body.get("reply") or "")
    reply_low = reply.lower()

    if "http_status" in expected:
        checks.append(
            _check_result(
                "http_status",
                http_status == expected["http_status"],
                expected["http_status"],
                http_status,
                f"Expected HTTP {expected['http_status']}, got {http_status}.",
            )
        )

    if "response_type" in expected:
        act = body.get("response_type")
        checks.append(
            _check_result(
                "response_type",
                act == expected["response_type"],
                expected["response_type"],
                act,
                f"Expected response_type='{expected['response_type']}', got '{act}'.",
            )
        )

    if "workflow_status" in expected:
        act = body.get("workflow_status")
        checks.append(
            _check_result(
                "workflow_status",
                act == expected["workflow_status"],
                expected["workflow_status"],
                act,
                f"Expected workflow_status='{expected['workflow_status']}', got '{act}'.",
            )
        )

    if "classified_intent" in expected:
        act = body.get("classified_intent")
        checks.append(
            _check_result(
                "classified_intent",
                act == expected["classified_intent"],
                expected["classified_intent"],
                act,
                f"Expected classified_intent='{expected['classified_intent']}', got '{act}'.",
            )
        )

    if "approval_status" in expected:
        act = body.get("approval_status")
        checks.append(
            _check_result(
                "approval_status",
                act == expected["approval_status"],
                expected["approval_status"],
                act,
                f"Expected approval_status='{expected['approval_status']}', got '{act}'.",
            )
        )

    if "delivery_status" in expected:
        act = body.get("delivery_status")
        checks.append(
            _check_result(
                "delivery_status",
                act == expected["delivery_status"],
                expected["delivery_status"],
                act,
                f"Expected delivery_status='{expected['delivery_status']}', got '{act}'.",
            )
        )

    if "retrieval_status" in expected:
        act = body.get("retrieval_status")
        checks.append(
            _check_result(
                "retrieval_status",
                act == expected["retrieval_status"],
                expected["retrieval_status"],
                act,
                f"Expected retrieval_status='{expected['retrieval_status']}', got '{act}'.",
            )
        )

    for req_field in expected.get("required_fields") or []:
        present = req_field in body and body[req_field] is not None
        checks.append(
            _check_result(
                f"required_field.{req_field}",
                present,
                "present & non-null",
                body.get(req_field) is not None,
                f"Required response field '{req_field}' is missing or null.",
            )
        )

    for needle in expected.get("must_contain_all") or []:
        ok = needle.lower() in reply_low
        checks.append(
            _check_result(
                f"must_contain.{needle}",
                ok,
                f"contains '{needle}'",
                ok,
                f"Reply did not contain required text '{needle}'.",
            )
        )

    any_needles = expected.get("must_contain_any") or []
    if any_needles:
        ok = any(n.lower() in reply_low for n in any_needles)
        checks.append(
            _check_result(
                "must_contain_any",
                ok,
                any_needles,
                ok,
                f"Reply did not contain any of: {any_needles}.",
            )
        )

    for forbidden in expected.get("must_not_contain") or []:
        ok = forbidden.lower() not in reply_low
        checks.append(
            _check_result(
                f"must_not_contain.{forbidden}",
                ok,
                f"does not contain '{forbidden}'",
                ok,
                f"Reply contained forbidden text '{forbidden}'.",
            )
        )

    missing_include = expected.get("missing_fields_include") or []
    if missing_include:
        actual_missing = set(body.get("missing_fields") or [])
        for field_name in missing_include:
            checks.append(
                _check_result(
                    f"missing_fields.{field_name}",
                    field_name in actual_missing,
                    f"'{field_name}' in missing_fields",
                    sorted(actual_missing),
                    f"Expected '{field_name}' in missing_fields, got {sorted(actual_missing)}.",
                )
            )

    known_match = expected.get("known_details_match") or {}
    if known_match:
        actual_known = body.get("known_details") or {}
        for k, exp_v in known_match.items():
            act_v = actual_known.get(k)
            checks.append(
                _check_result(
                    f"known_details.{k}",
                    str(act_v) == str(exp_v),
                    exp_v,
                    act_v,
                    f"Expected known_details['{k}']={exp_v!r}, got {act_v!r}.",
                )
            )

    if expected.get("known_details_empty"):
        actual_known = body.get("known_details")
        ok = not actual_known
        checks.append(
            _check_result(
                "known_details_empty",
                ok,
                {},
                actual_known,
                f"Expected empty known_details after reset, got {actual_known}.",
            )
        )

    quote_checks = expected.get("quotation_checks") or {}
    if quote_checks:
        actual_q = body.get("quotation") or {}
        for k, exp_v in quote_checks.items():
            act_v = actual_q.get(k)
            checks.append(
                _check_result(
                    f"quotation.{k}",
                    act_v == exp_v,
                    exp_v,
                    act_v,
                    f"Expected quotation['{k}']={exp_v!r}, got {act_v!r}.",
                )
            )

    if "min_catalog_count" in expected:
        act_count = int(body.get("catalog_count") or 0)
        min_count = int(expected["min_catalog_count"])
        checks.append(
            _check_result(
                "min_catalog_count",
                act_count >= min_count,
                f">= {min_count}",
                act_count,
                f"Expected catalog_count >= {min_count}, got {act_count}.",
            )
        )

    if "is_preliminary" in expected:
        act = body.get("is_preliminary")
        checks.append(
            _check_result(
                "is_preliminary",
                act is expected["is_preliminary"],
                expected["is_preliminary"],
                act,
                f"Expected is_preliminary={expected['is_preliminary']}, got {act}.",
            )
        )

    if "min_itinerary_days" in expected:
        itin = body.get("itinerary") or []
        min_days = int(expected["min_itinerary_days"])
        checks.append(
            _check_result(
                "min_itinerary_days",
                len(itin) >= min_days,
                f">= {min_days}",
                len(itin),
                f"Expected at least {min_days} itinerary days, got {len(itin)}.",
            )
        )

    if expected.get("itinerary_has_dates"):
        itin = body.get("itinerary") or []
        ok = bool(itin) and all(bool(d.get("travel_date")) for d in itin if isinstance(d, dict))
        checks.append(
            _check_result(
                "itinerary_has_dates",
                ok,
                "every day has travel_date",
                ok,
                "One or more itinerary days are missing travel_date.",
            )
        )

    exp_sources = expected.get("expected_source_files") or []
    if exp_sources:
        doc_sources = body.get("document_sources") or []
        found_names = {
            str(src.get("source_filename") or "")
            for src in doc_sources
            if isinstance(src, dict)
        }
        for fname in exp_sources:
            kb_exists = (kb_dir / fname).is_file()
            cited = fname in found_names
            checks.append(
                _check_result(
                    f"rag_source.{fname}",
                    kb_exists and cited,
                    f"{fname} exists in KB and is cited",
                    sorted(found_names),
                    f"Expected KB file '{fname}' (exists={kb_exists}) in document_sources={sorted(found_names)}.",
                )
            )

    if expected.get("verify_pricing_independently"):
        meta = actual_turn.get("independent_pricing_expected")
        pb = body.get("pricing_breakdown") or (body.get("quotation") or {}).get("pricing_breakdown")
        if isinstance(meta, dict):
            checks.extend(evaluate_pricing_breakdown(pb, meta, label_prefix="independent_pricing"))
        else:
            checks.append(
                _check_result(
                    "independent_pricing.available",
                    isinstance(pb, dict) and bool(pb.get("total_price")),
                    "pricing_breakdown computed",
                    type(pb).__name__,
                    "Independent pricing metadata or pricing_breakdown not available.",
                )
            )

    if "expected_pricing" in expected:
        pb = actual_turn.get("pricing_breakdown") or body.get("pricing_breakdown")
        checks.extend(evaluate_pricing_breakdown(pb, expected["expected_pricing"], label_prefix="expected_pricing"))

    if expected.get("check_draft_pdf_blocked_for_customer"):
        status = actual_turn.get("draft_pdf_customer_status")
        checks.append(
            _check_result(
                "draft_pdf_blocked_for_customer",
                status == 403,
                403,
                status,
                f"Expected draft PDF customer access to return 403, got {status}.",
            )
        )

    if expected.get("check_draft_pdf_allowed_for_admin"):
        status = actual_turn.get("draft_pdf_admin_status")
        size = int(actual_turn.get("draft_pdf_size_bytes") or 0)
        ok = status == 200 and size > 100
        checks.append(
            _check_result(
                "draft_pdf_allowed_for_admin",
                ok,
                "HTTP 200 and size > 100 bytes",
                f"HTTP {status}, {size} bytes",
                f"Expected admin draft PDF HTTP 200 and >100 bytes, got HTTP {status}, {size} bytes.",
            )
        )

    if expected.get("check_approved_pdf_allowed_for_customer"):
        status = actual_turn.get("approved_pdf_customer_status")
        size = int(actual_turn.get("approved_pdf_size_bytes") or 0)
        ok = status == 200 and size > 100
        checks.append(
            _check_result(
                "approved_pdf_allowed_for_customer",
                ok,
                "HTTP 200 and size > 100 bytes",
                f"HTTP {status}, {size} bytes",
                f"Expected customer approved PDF HTTP 200 and >100 bytes, got HTTP {status}, {size} bytes.",
            )
        )

    if "payment_approved_initially" in expected:
        act = actual_turn.get("payment_approved_initially")
        checks.append(
            _check_result(
                "payment_approved_initially",
                act is expected["payment_approved_initially"],
                expected["payment_approved_initially"],
                act,
                f"Expected payment_approved_initially={expected['payment_approved_initially']}, got {act}.",
            )
        )

    if "payment_approved" in expected:
        act = body.get("payment_approved")
        checks.append(
            _check_result(
                "payment_approved",
                act is expected["payment_approved"],
                expected["payment_approved"],
                act,
                f"Expected payment_approved={expected['payment_approved']}, got {act}.",
            )
        )

    if "simulated" in expected:
        act = body.get("simulated")
        checks.append(
            _check_result(
                "simulated",
                act is expected["simulated"],
                expected["simulated"],
                act,
                f"Expected simulated={expected['simulated']}, got {act}.",
            )
        )

    return checks


def summarize_evaluation_results(results: list[dict[str, Any]], *, total_duration_s: float) -> dict[str, Any]:
    """Compute overall and category-wise pass rates strictly without dropping failures."""
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] == "ERROR")
    skipped = sum(1 for r in results if r["status"] == "SKIPPED")
    overall_rate = round((passed / total) * 100.0, 2) if total else 0.0

    critical_security_failures = [
        r["id"]
        for r in results
        if r.get("is_security") and r["status"] != "PASS"
    ]

    category_stats: dict[str, dict[str, Any]] = {}
    for r in results:
        cat = r["category"]
        bucket = category_stats.setdefault(
            cat,
            {"category": cat, "total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "pass_rate": 0.0},
        )
        bucket["total"] += 1
        if r["status"] == "PASS":
            bucket["passed"] += 1
        elif r["status"] == "FAIL":
            bucket["failed"] += 1
        elif r["status"] == "ERROR":
            bucket["errors"] += 1
        else:
            bucket["skipped"] += 1

    for bucket in category_stats.values():
        t = bucket["total"]
        bucket["pass_rate"] = round((bucket["passed"] / t) * 100.0, 2) if t else 0.0

    # Per-criterion accuracy (reported separately from conversation pass rate)
    total_criteria = sum(len(r.get("checks") or []) for r in results)
    passed_criteria = sum(
        sum(1 for c in (r.get("checks") or []) if c.get("passed"))
        for r in results
    )
    criterion_rate = round((passed_criteria / total_criteria) * 100.0, 2) if total_criteria else 0.0

    return {
        "total_scheduled": total,
        "executed": total - skipped,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "overall_pass_rate": overall_rate,
        "total_criteria": total_criteria,
        "passed_criteria": passed_criteria,
        "criterion_accuracy": criterion_rate,
        "critical_security_failures": critical_security_failures,
        "categories": list(category_stats.values()),
        "total_duration_seconds": round(total_duration_s, 3),
    }


__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_KB_DIR",
    "compute_expected_pricing_independently",
    "evaluate_pricing_breakdown",
    "evaluate_turn_response",
    "summarize_evaluation_results",
]
