"""Deterministic sightseeing information retrieval tool backed by synthetic CSV data.

Searches sightseeing.csv (joined via destinations.csv) using exact DATA_SCHEMA.md
column names and clearly distinguishes synthetic test data from verified
real-world attraction details.
"""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from app.tools.database_lookup import (
    load_dataset,
    normalize_nullable_str,
    parse_bool,
    parse_decimal,
    resolve_destination,
)

SYNTHETIC_DATA_NOTICE = (
    "All attraction entry fees and operating details are synthetic test values "
    "and must not be presented as verified real-world information."
)


def get_sightseeing_info_data(
    destination: str,
    attraction_type: str | None = None,
    max_duration_hours: float | Decimal | None = None,
    max_entry_fee_adult: float | Decimal | None = None,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Retrieve active sightseeing attractions for a destination with optional filters."""
    try:
        max_dur = Decimal(str(max_duration_hours)) if max_duration_hours is not None else None
        if max_dur is not None and max_dur <= 0:
            raise ValueError("max_duration_hours must be greater than 0.")
        max_fee = Decimal(str(max_entry_fee_adult)) if max_entry_fee_adult is not None else None
        if max_fee is not None and max_fee < 0:
            raise ValueError("max_entry_fee_adult cannot be negative.")
    except ValueError as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "is_synthetic": True,
            "data_notice": SYNTHETIC_DATA_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    try:
        dest_row, dest_err = resolve_destination(destination, data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "is_synthetic": True,
            "data_notice": SYNTHETIC_DATA_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    if dest_err or dest_row is None:
        return {
            "status": "empty",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "is_synthetic": True,
            "data_notice": SYNTHETIC_DATA_NOTICE,
            "count": 0,
            "results": [],
            "error": None,
            "message": dest_err or "Destination not found.",
        }

    dest_id = dest_row["destination_id"]
    dest_name = dest_row["destination_name"]

    try:
        rows = load_dataset("sightseeing", data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "is_synthetic": True,
            "data_notice": SYNTHETIC_DATA_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    type_filter = attraction_type.strip().lower() if attraction_type and attraction_type.strip() else None
    matches: list[dict[str, Any]] = []

    for row in rows:
        if row.get("destination_id", "").strip().lower() != dest_id.lower():
            continue

        try:
            if not parse_bool(row.get("is_active", ""), "is_active"):
                continue

            row_type = row.get("attraction_type", "").strip()
            if type_filter and row_type.lower() != type_filter:
                continue

            visit_duration = parse_decimal(row.get("visit_duration_hours", ""), "visit_duration_hours")
            if visit_duration is None or visit_duration <= 0:
                continue
            if max_dur is not None and visit_duration > max_dur:
                continue

            entry_fee_adult = parse_decimal(
                row.get("entry_fee_adult", ""), "entry_fee_adult", allow_null=True
            )
            entry_fee_child = parse_decimal(
                row.get("entry_fee_child", ""), "entry_fee_child", allow_null=True
            )
            if entry_fee_adult is not None and entry_fee_adult < 0:
                continue
            if entry_fee_child is not None and entry_fee_child < 0:
                continue
            if max_fee is not None:
                if entry_fee_adult is None or entry_fee_adult > max_fee:
                    continue
        except ValueError:
            continue

        matches.append(
            {
                "attraction_id": row["attraction_id"],
                "destination_id": row["destination_id"],
                "attraction_name": row["attraction_name"],
                "attraction_type": row_type,
                "visit_duration_hours": float(visit_duration),
                "entry_fee_adult": float(entry_fee_adult) if entry_fee_adult is not None else None,
                "entry_fee_child": float(entry_fee_child) if entry_fee_child is not None else None,
                "opening_time": normalize_nullable_str(row.get("opening_time")),
                "closing_time": normalize_nullable_str(row.get("closing_time")),
                "description": row.get("description", ""),
                "is_active": True,
                "is_synthetic": True,
            }
        )

    matches.sort(key=lambda item: item["attraction_id"])

    if not matches:
        reason = f"No active sightseeing attractions found for '{dest_name}' ({dest_id})"
        if attraction_type:
            reason += f" matching attraction type '{attraction_type.strip()}'"
        reason += "."
        return {
            "status": "empty",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "is_synthetic": True,
            "data_notice": SYNTHETIC_DATA_NOTICE,
            "count": 0,
            "results": [],
            "error": None,
            "message": reason,
        }

    return {
        "status": "ok",
        "destination": destination,
        "destination_id": dest_id,
        "destination_name": dest_name,
        "is_synthetic": True,
        "data_notice": SYNTHETIC_DATA_NOTICE,
        "count": len(matches),
        "results": matches,
        "error": None,
        "message": f"Found {len(matches)} active sightseeing attraction(s) for '{dest_name}'.",
    }


@tool
def get_sightseeing_info(
    destination: str,
    attraction_type: str | None = None,
    max_duration_hours: float | None = None,
    max_entry_fee_adult: float | None = None,
) -> str:
    """Retrieve active sightseeing attractions for a destination from synthetic data.

    Returns JSON containing attraction details, visit durations, synthetic entry
    fees, operating times, and a clear synthetic-data notice.
    """
    result = get_sightseeing_info_data(
        destination=destination,
        attraction_type=attraction_type,
        max_duration_hours=max_duration_hours,
        max_entry_fee_adult=max_entry_fee_adult,
    )
    return json.dumps(result, ensure_ascii=False)
