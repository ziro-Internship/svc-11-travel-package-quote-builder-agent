"""Automated data quality validation script for SVC-11 synthetic CSV datasets.

Runs all 23 quality checks against `data/*.csv`, using the real Day 6/7
lookup schemas and deterministic pricing calculator (`calc_package_price_data`).
Never fabricates pass results.

Usage:
    python scripts/validate_data.py
    python scripts/validate_data.py --json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.tools.database_lookup import APPROVED_DATASETS, load_dataset
from app.tools.price_calculator import EXPECTED_GST_RATE, calc_package_price_data

DATA_DIR = PROJECT_ROOT / "data"
SECRET_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,}|gsk_[0-9A-Za-z]{20,})")


def _record_check(
    results: list[dict[str, Any]],
    name: str,
    dataset: str,
    checked: int,
    violations: list[str],
) -> None:
    results.append(
        {
            "check": name,
            "dataset": dataset,
            "records_checked": checked,
            "status": "PASS" if not violations else "FAIL",
            "violations": len(violations),
            "details": "; ".join(violations[:3]) if violations else "OK",
        }
    )


def run_validation(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    # 1. All expected dataset files exist
    missing_files = [
        spec["filename"]
        for spec in APPROVED_DATASETS.values()
        if not (data_dir / spec["filename"]).is_file()
    ]
    _record_check(
        results,
        "1. Expected dataset files exist",
        "all (8 CSVs)",
        len(APPROVED_DATASETS),
        missing_files,
    )
    if missing_files:
        return {"overall_status": "FAIL", "checks": results, "summary": {}}

    # 2. CSV headers match documented schemas
    header_violations: list[str] = []
    for ds_name, spec in APPROVED_DATASETS.items():
        path = data_dir / spec["filename"]
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            actual_headers = next(reader, [])
        expected = list(spec["required_columns"])
        if actual_headers != expected:
            header_violations.append(f"{ds_name}: expected {len(expected)} cols, got {len(actual_headers)}")
    _record_check(results, "2. CSV headers match documented schemas", "all (8 CSVs)", len(APPROVED_DATASETS), header_violations)

    # Load all datasets
    data: dict[str, list[dict[str, str]]] = {name: load_dataset(name, data_dir=data_dir) for name in APPROVED_DATASETS}

    # 3. Actual record counts calculated
    counts = {name: len(rows) for name, rows in data.items()}
    total_records = sum(counts.values())
    empty_ds = [k for k, v in counts.items() if v == 0]
    _record_check(results, "3. Actual record counts non-empty", "all (8 CSVs)", total_records, empty_ds)

    # 4. Primary keys are unique
    pk_violations: list[str] = []
    pk_checked = 0
    for ds_name, spec in APPROVED_DATASETS.items():
        pk_col = spec["primary_key"]
        seen: set[str] = set()
        for row in data[ds_name]:
            pk_checked += 1
            val = row.get(pk_col, "").strip()
            if not val:
                pk_violations.append(f"{ds_name}: empty {pk_col}")
            elif val in seen:
                pk_violations.append(f"{ds_name}: duplicate {pk_col}={val}")
            seen.add(val)
    _record_check(results, "4. Primary keys are unique", "all (8 CSVs)", pk_checked, pk_violations)

    # 5. Mandatory fields are not empty (allow known nullable columns)
    nullable_cols = {
        "transport_rates": {"rate_per_km"},
        "quotations": {"approved_by", "approved_at", "approved_version", "pdf_path", "sent_at"},
        "itinerary": {"attraction_id"},
    }
    empty_violations: list[str] = []
    cell_checked = 0
    for ds_name, rows in data.items():
        allowed_null = nullable_cols.get(ds_name, set())
        for r_idx, row in enumerate(rows, 1):
            for col, val in row.items():
                if col in allowed_null:
                    continue
                cell_checked += 1
                if not str(val).strip():
                    empty_violations.append(f"{ds_name} row {r_idx}: empty {col}")
    _record_check(results, "5. Mandatory fields are not empty", "all (8 CSVs)", total_records, empty_violations)

    # Build lookup sets for FK checks
    dest_ids = {r["destination_id"] for r in data["destinations"]}
    req_by_id = {r["request_id"]: r for r in data["trip_requests"]}
    hr_by_id = {r["hotel_rate_id"]: r for r in data["hotel_rates"]}
    tr_by_id = {r["transport_rate_id"]: r for r in data["transport_rates"]}
    att_by_id = {r["attraction_id"]: r for r in data["sightseeing"]}
    pr_by_id = {r["rule_id"]: r for r in data["pricing_rules"]}
    qte_by_id = {r["quote_id"]: r for r in data["quotations"]}

    # 6. Foreign key relationships are valid
    fk_violations: list[str] = []
    fk_checked = 0
    for ds in ("trip_requests", "hotel_rates", "transport_rates", "sightseeing", "itinerary"):
        for row in data[ds]:
            fk_checked += 1
            if row["destination_id"] not in dest_ids:
                fk_violations.append(f"{ds}: bad destination_id {row['destination_id']}")
    for row in data["quotations"]:
        fk_checked += 4
        if row["request_id"] not in req_by_id:
            fk_violations.append(f"quotations {row['quote_id']}: bad request_id")
        if row["hotel_rate_id"] not in hr_by_id:
            fk_violations.append(f"quotations {row['quote_id']}: bad hotel_rate_id")
        if row["transport_rate_id"] not in tr_by_id:
            fk_violations.append(f"quotations {row['quote_id']}: bad transport_rate_id")
        if row["rule_id"] not in pr_by_id:
            fk_violations.append(f"quotations {row['quote_id']}: bad rule_id")
    for row in data["itinerary"]:
        fk_checked += 1
        if row["quote_id"] not in qte_by_id:
            fk_violations.append(f"itinerary {row['itinerary_id']}: bad quote_id")
        if row["attraction_id"]:
            fk_checked += 1
            if row["attraction_id"] not in att_by_id:
                fk_violations.append(f"itinerary {row['itinerary_id']}: bad attraction_id")
    _record_check(results, "6. Foreign key relationships are valid", "all child tables", fk_checked, fk_violations)

    # 7. Travel start dates not after end dates
    date_order_v = [
        f"{r['request_id']}"
        for r in data["trip_requests"]
        if date.fromisoformat(r["start_date"]) > date.fromisoformat(r["end_date"])
    ]
    _record_check(results, "7. Start dates not after end dates", "trip_requests", len(data["trip_requests"]), date_order_v)

    # 8. Duration and nights consistent with travel dates
    dur_v: list[str] = []
    for r in data["trip_requests"]:
        sd = date.fromisoformat(r["start_date"])
        ed = date.fromisoformat(r["end_date"])
        expected_nights = (ed - sd).days
        expected_days = expected_nights + 1
        if int(r["nights"]) != expected_nights or int(r["duration_days"]) != expected_days:
            dur_v.append(r["request_id"])
    _record_check(results, "8. Duration and nights match dates", "trip_requests", len(data["trip_requests"]), dur_v)

    # 9. Adult counts valid (>= 1)
    adult_v = [r["request_id"] for r in data["trip_requests"] if int(r["adults"]) < 1]
    _record_check(results, "9. Adult counts valid (>= 1)", "trip_requests", len(data["trip_requests"]), adult_v)

    # 10. Child counts non-negative
    child_v = [r["request_id"] for r in data["trip_requests"] if int(r["children"]) < 0]
    _record_check(results, "10. Child counts non-negative", "trip_requests", len(data["trip_requests"]), child_v)

    # 11. Hotel room capacity sufficient
    room_v: list[str] = []
    for q in data["quotations"]:
        req = req_by_id[q["request_id"]]
        hr = hr_by_id[q["hotel_rate_id"]]
        travellers = int(req["adults"]) + int(req["children"])
        capacity = int(q["room_count"]) * int(hr["max_occupancy"])
        if capacity < travellers:
            room_v.append(q["quote_id"])
    _record_check(results, "11. Hotel room capacity sufficient", "quotations", len(data["quotations"]), room_v)

    # 12. Vehicle capacity sufficient
    veh_v: list[str] = []
    for q in data["quotations"]:
        req = req_by_id[q["request_id"]]
        tr = tr_by_id[q["transport_rate_id"]]
        travellers = int(req["adults"]) + int(req["children"])
        if int(tr["seating_capacity"]) < travellers:
            veh_v.append(q["quote_id"])
    _record_check(results, "12. Vehicle capacity sufficient", "quotations", len(data["quotations"]), veh_v)

    # 13. Hotel rates positive
    hr_rate_v = [r["hotel_rate_id"] for r in data["hotel_rates"] if Decimal(r["rate_per_night"]) <= 0]
    _record_check(results, "13. Hotel rates positive", "hotel_rates", len(data["hotel_rates"]), hr_rate_v)

    # 14. Transportation rates valid
    tr_rate_v: list[str] = []
    for r in data["transport_rates"]:
        if r["rate_type"] == "Per Day" and (not r["rate_per_day"] or Decimal(r["rate_per_day"]) <= 0):
            tr_rate_v.append(r["transport_rate_id"])
        if Decimal(r["driver_allowance"]) < 0 or Decimal(r["extra_km_rate"]) < 0:
            tr_rate_v.append(r["transport_rate_id"])
    _record_check(results, "14. Transportation rates valid", "transport_rates", len(data["transport_rates"]), tr_rate_v)

    # 15. Sightseeing charges non-negative
    ss_v = [
        r["attraction_id"]
        for r in data["sightseeing"]
        if Decimal(r["entry_fee_adult"]) < 0 or Decimal(r["entry_fee_child"]) < 0
    ]
    _record_check(results, "15. Sightseeing charges non-negative", "sightseeing", len(data["sightseeing"]), ss_v)

    # 16. Rate validity periods consistent
    val_v: list[str] = []
    val_checked = 0
    for ds, start_c, end_c in (
        ("hotel_rates", "valid_from", "valid_to"),
        ("transport_rates", "valid_from", "valid_to"),
        ("pricing_rules", "effective_from", "effective_to"),
    ):
        for r in data[ds]:
            val_checked += 1
            if date.fromisoformat(r[end_c]) < date.fromisoformat(r[start_c]):
                val_v.append(f"{ds}:{r[APPROVED_DATASETS[ds]['primary_key']]}")
    _record_check(results, "16. Rate validity periods consistent", "rates & pricing_rules", val_checked, val_v)

    # 17. Currency fields contain supported INR values
    curr_v: list[str] = []
    curr_checked = 0
    for ds in ("hotel_rates", "transport_rates", "pricing_rules", "quotations"):
        for r in data[ds]:
            curr_checked += 1
            if r["currency"] != "INR":
                curr_v.append(f"{ds}:{r['currency']}")
    _record_check(results, "17. Currency fields equal INR", "rates, rules, quotations", curr_checked, curr_v)

    # 18. Quotation totals match deterministic pricing calculations
    price_v: list[str] = []
    # Collect attraction_ids per quote from itinerary.csv
    atts_by_quote: dict[str, list[str]] = {}
    for it in data["itinerary"]:
        if it["attraction_id"]:
            atts_by_quote.setdefault(it["quote_id"], []).append(it["attraction_id"])

    for q in data["quotations"]:
        req = req_by_id[q["request_id"]]
        calc = calc_package_price_data(
            hotel_rate_id=q["hotel_rate_id"],
            transport_rate_id=q["transport_rate_id"],
            rule_id=q["rule_id"],
            rooms=int(q["room_count"]),
            nights=int(req["nights"]),
            transport_days=int(req["duration_days"]),
            adults=int(req["adults"]),
            children=int(req["children"]),
            attraction_ids=atts_by_quote.get(q["quote_id"], []),
            additional_cost=Decimal(q["additional_cost"]),
            travel_date=req["start_date"],
            currency="INR",
            data_dir=data_dir,
        )
        if calc["status"] != "ok":
            price_v.append(f"{q['quote_id']}: calc error ({calc['error']})")
            continue
        for fld in ("hotel_cost", "transport_cost", "sightseeing_cost", "subtotal", "markup_amount", "gst_amount", "total_price"):
            if Decimal(q[fld]) != Decimal(calc[fld]):
                price_v.append(f"{q['quote_id']}.{fld}: csv={q[fld]} calc={calc[fld]}")
    _record_check(results, "18. Quotation totals match price_calculator", "quotations", len(data["quotations"]), price_v)

    # 19. GST and markup match configured pricing rules
    rule_v: list[str] = []
    for r in data["pricing_rules"]:
        if Decimal(r["gst_percentage"]) != EXPECTED_GST_RATE:
            rule_v.append(f"{r['rule_id']}: gst={r['gst_percentage']}")
        if r["markup_type"] not in {"Percentage", "Fixed"}:
            rule_v.append(f"{r['rule_id']}: bad markup_type")
    _record_check(results, "19. GST (5%) and markup rules valid", "pricing_rules", len(data["pricing_rules"]), rule_v)

    # 20. Itinerary day numbers match trip duration
    it_days_v: list[str] = []
    days_by_quote: dict[str, list[int]] = {}
    for it in data["itinerary"]:
        days_by_quote.setdefault(it["quote_id"], []).append(int(it["day_number"]))
    for q in data["quotations"]:
        req = req_by_id[q["request_id"]]
        expected_days = list(range(1, int(req["duration_days"]) + 1))
        actual_days = sorted(days_by_quote.get(q["quote_id"], []))
        if actual_days != expected_days:
            it_days_v.append(f"{q['quote_id']}: got {actual_days}")
    _record_check(results, "20. Itinerary day numbers match duration", "itinerary", len(data["itinerary"]), it_days_v)

    # 21. Travel enquiries match structured record attributes
    enq_v: list[str] = []
    dest_name_by_id = {d["destination_id"]: d["destination_name"] for d in data["destinations"]}
    for r in data["trip_requests"]:
        txt = r["raw_request"]
        if (
            dest_name_by_id[r["destination_id"]].lower() not in txt.lower()
            or r["start_date"] not in txt
            or r["end_date"] not in txt
            or r["budget"] not in txt.replace(",", "")
        ):
            enq_v.append(r["request_id"])
    _record_check(results, "21. Enquiries match structured attributes", "trip_requests", len(data["trip_requests"]), enq_v)

    # 22. Approval and delivery status fields logically consistent
    app_v: list[str] = []
    for q in data["quotations"]:
        st = q["quote_status"]
        if st == "Approved":
            if not (q["approved_by"] and q["approved_at"] and q["approved_version"] == q["quote_version"]):
                app_v.append(f"{q['quote_id']}: Approved missing metadata")
        elif st == "Sent":
            if not (q["approved_by"] and q["approved_at"] and q["approved_version"] == q["quote_version"] and q["sent_at"] and q["pdf_path"]):
                app_v.append(f"{q['quote_id']}: Sent missing approval/delivery metadata")
        elif st in {"Draft", "Pending Approval", "Rejected"}:
            if q["sent_at"]:
                app_v.append(f"{q['quote_id']}: {st} cannot have sent_at")
    _record_check(results, "22. Approval & delivery status consistent", "quotations", len(data["quotations"]), app_v)

    # 23. No API credentials or real-looking PII secrets
    sec_v: list[str] = []
    for ds_name, spec in APPROVED_DATASETS.items():
        text = (data_dir / spec["filename"]).read_text(encoding="utf-8")
        if SECRET_PATTERN.search(text):
            sec_v.append(ds_name)
    _record_check(results, "23. No API credentials detected", "all (8 CSVs)", len(APPROVED_DATASETS), sec_v)

    all_passed = all(c["status"] == "PASS" for c in results)
    return {
        "overall_status": "PASS" if all_passed else "FAIL",
        "total_checks": len(results),
        "passed_checks": sum(1 for c in results if c["status"] == "PASS"),
        "failed_checks": sum(1 for c in results if c["status"] == "FAIL"),
        "record_counts": counts,
        "total_records": total_records,
        "checks": results,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate synthetic CSV datasets.")
    ap.add_argument("--json", action="store_true", help="Output JSON report.")
    args = ap.parse_args()
    report = run_validation()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Overall Status: {report['overall_status']} ({report['passed_checks']}/{report['total_checks']} passed)")
        print(f"Total Records: {report['total_records']}")
        for c in report["checks"]:
            print(f"- [{c['status']}] {c['check']} ({c['dataset']}, n={c['records_checked']}, violations={c['violations']})" + (f" -> {c['details']}" if c['violations'] else ""))
    sys.exit(0 if report["overall_status"] == "PASS" else 1)
