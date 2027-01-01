"""Safe, deterministic CSV dataset lookup utilities and LangChain tool.

Supports loading records from approved datasets defined in DATA_SCHEMA.md,
validating dataset names and mandatory columns, preventing path traversal,
and looking up records by unique primary key or destination.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# Canonical dataset definitions aligned with DATA_SCHEMA.md
APPROVED_DATASETS: dict[str, dict[str, Any]] = {
    "destinations": {
        "filename": "destinations.csv",
        "primary_key": "destination_id",
        "required_columns": (
            "destination_id",
            "destination_name",
            "state",
            "country",
            "destination_type",
            "recommended_days",
            "best_season",
            "description",
            "is_active",
        ),
        "sensitive_columns": (),
    },
    "trip_requests": {
        "filename": "trip_requests.csv",
        "primary_key": "request_id",
        "required_columns": (
            "request_id",
            "customer_id",
            "customer_name",
            "raw_request",
            "destination_id",
            "start_date",
            "end_date",
            "duration_days",
            "nights",
            "adults",
            "children",
            "budget",
            "hotel_category",
            "transport_preference",
            "special_requirements",
            "request_status",
            "created_at",
        ),
        "sensitive_columns": ("customer_name", "raw_request"),
    },
    "hotel_rates": {
        "filename": "hotel_rates.csv",
        "primary_key": "hotel_rate_id",
        "required_columns": (
            "hotel_rate_id",
            "hotel_id",
            "hotel_name",
            "destination_id",
            "hotel_category",
            "room_type",
            "max_occupancy",
            "rate_per_night",
            "meal_plan",
            "valid_from",
            "valid_to",
            "currency",
            "rate_source",
            "is_active",
        ),
        "sensitive_columns": (),
    },
    "transport_rates": {
        "filename": "transport_rates.csv",
        "primary_key": "transport_rate_id",
        "required_columns": (
            "transport_rate_id",
            "vehicle_id",
            "destination_id",
            "vehicle_type",
            "seating_capacity",
            "rate_type",
            "rate_per_day",
            "rate_per_km",
            "included_km_per_day",
            "extra_km_rate",
            "driver_allowance",
            "ac_available",
            "valid_from",
            "valid_to",
            "currency",
            "rate_source",
            "is_active",
        ),
        "sensitive_columns": (),
    },
    "sightseeing": {
        "filename": "sightseeing.csv",
        "primary_key": "attraction_id",
        "required_columns": (
            "attraction_id",
            "destination_id",
            "attraction_name",
            "attraction_type",
            "visit_duration_hours",
            "entry_fee_adult",
            "entry_fee_child",
            "opening_time",
            "closing_time",
            "description",
            "is_active",
        ),
        "sensitive_columns": (),
    },
    "pricing_rules": {
        "filename": "pricing_rules.csv",
        "primary_key": "rule_id",
        "required_columns": (
            "rule_id",
            "client_id",
            "markup_type",
            "markup_value",
            "gst_percentage",
            "gst_base",
            "currency",
            "rounding_precision",
            "effective_from",
            "effective_to",
            "is_active",
        ),
        "sensitive_columns": (),
    },
    "quotations": {
        "filename": "quotations.csv",
        "primary_key": "quote_id",
        "required_columns": (
            "quote_id",
            "request_id",
            "hotel_rate_id",
            "transport_rate_id",
            "rule_id",
            "room_count",
            "hotel_cost",
            "transport_cost",
            "sightseeing_cost",
            "additional_cost",
            "subtotal",
            "markup_amount",
            "gst_amount",
            "total_price",
            "currency",
            "quote_version",
            "quote_status",
            "approved_by",
            "approved_at",
            "approved_version",
            "pdf_path",
            "sent_at",
            "created_at",
        ),
        "sensitive_columns": (),
    },
    "itinerary": {
        "filename": "itinerary.csv",
        "primary_key": "itinerary_id",
        "required_columns": (
            "itinerary_id",
            "quote_id",
            "day_number",
            "travel_date",
            "destination_id",
            "attraction_id",
            "activity_sequence",
            "activity_name",
            "start_time",
            "end_time",
            "transport_required",
            "notes",
        ),
        "sensitive_columns": (),
    },
}

_NULL_TOKENS = {"", "null", "none", "n/a", "na"}
_SAFE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ISO_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def parse_bool(value: Any, field_name: str = "boolean") -> bool:
    """Parse a CSV boolean value strictly."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value for '{field_name}': {value!r}")


def parse_iso_date(value: str, field_name: str = "date") -> date:
    """Parse a strict YYYY-MM-DD date string."""
    text = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"Invalid date format for '{field_name}': {value!r}. Expected YYYY-MM-DD.")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date for '{field_name}': {value!r}.") from exc


def parse_decimal(
    value: Any,
    field_name: str = "value",
    *,
    allow_null: bool = False,
) -> Decimal | None:
    """Parse a Decimal value from a CSV cell, preserving NULL as None when allowed."""
    if value is None:
        if allow_null:
            return None
        raise ValueError(f"Missing required numeric value for '{field_name}'.")
    text = str(value).strip()
    if text.lower() in _NULL_TOKENS:
        if allow_null:
            return None
        raise ValueError(f"Missing required numeric value for '{field_name}'.")
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric value for '{field_name}': {value!r}") from exc


def parse_int(
    value: Any,
    field_name: str = "value",
    *,
    allow_null: bool = False,
) -> int | None:
    """Parse an integer value from a CSV cell."""
    if value is None:
        if allow_null:
            return None
        raise ValueError(f"Missing required integer value for '{field_name}'.")
    text = str(value).strip()
    if text.lower() in _NULL_TOKENS:
        if allow_null:
            return None
        raise ValueError(f"Missing required integer value for '{field_name}'.")
    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid integer value for '{field_name}': {value!r}") from exc
    if dec != int(dec):
        raise ValueError(f"Expected integer value for '{field_name}', got {value!r}")
    return int(dec)


def validate_currency(currency: str) -> str:
    """Validate and normalize a 3-letter ISO currency code."""
    code = str(currency).strip().upper()
    if not _ISO_CURRENCY_RE.fullmatch(code):
        raise ValueError(f"Invalid currency code: {currency!r}. Expected 3-letter ISO code (e.g. 'INR').")
    return code


def normalize_nullable_str(value: Any) -> str | None:
    """Convert empty/NULL tokens to None, otherwise return stripped text."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _NULL_TOKENS else text


def resolve_dataset_path(dataset_name: str, data_dir: Path | str | None = None) -> Path:
    """Validate dataset name and safely resolve its CSV path inside data_dir."""
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Dataset name must be a non-empty string.")

    raw = dataset_name.strip()
    # Explicitly block any path traversal or separator characters
    if (
        "\x00" in raw
        or "/" in raw
        or "\\" in raw
        or ".." in raw
        or not _SAFE_NAME_RE.fullmatch(raw)
    ):
        raise ValueError(f"Invalid dataset name: {dataset_name!r}. Path traversal is not permitted.")

    if raw not in APPROVED_DATASETS:
        allowed = ", ".join(sorted(APPROVED_DATASETS))
        raise ValueError(f"Unapproved dataset '{raw}'. Allowed datasets: {allowed}.")

    base_dir = Path(data_dir).resolve() if data_dir is not None else DEFAULT_DATA_DIR.resolve()
    filename = APPROVED_DATASETS[raw]["filename"]
    target = (base_dir / filename).resolve()

    if not target.is_relative_to(base_dir):
        raise ValueError(f"Resolved path for dataset '{raw}' escapes the allowed data directory.")

    return target


def load_dataset(dataset_name: str, data_dir: Path | str | None = None) -> list[dict[str, str]]:
    """Load an approved CSV dataset and validate required schema columns."""
    path = resolve_dataset_path(dataset_name, data_dir=data_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file '{path.name}' not found in '{path.parent}'."
        )

    spec = APPROVED_DATASETS[dataset_name.strip()]
    required = spec["required_columns"]

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"Dataset '{dataset_name}' is empty or missing a header row.")

            header_set = {col.strip() for col in reader.fieldnames if col is not None}
            missing = [col for col in required if col not in header_set]
            if missing:
                raise ValueError(
                    f"Dataset '{dataset_name}' is missing required column(s): {', '.join(missing)}."
                )

            rows: list[dict[str, str]] = []
            for row in reader:
                cleaned = {
                    (k.strip() if k is not None else ""): (v.strip() if v is not None else "")
                    for k, v in row.items()
                }
                rows.append(cleaned)
    except (csv.Error, UnicodeDecodeError, OSError) as exc:
        raise ValueError(f"Malformed or unreadable dataset '{dataset_name}': {exc}") from exc

    return rows


def sanitize_record(dataset_name: str, row: dict[str, str]) -> dict[str, str]:
    """Strip sensitive customer fields from datasets that contain personal/raw enquiry data."""
    spec = APPROVED_DATASETS[dataset_name.strip()]
    sensitive = set(spec.get("sensitive_columns", ()))
    if not sensitive:
        return dict(row)
    return {k: v for k, v in row.items() if k not in sensitive}


def get_active_destinations(data_dir: Path | str | None = None) -> list[dict[str, str]]:
    """Load all active destination rows from destinations.csv.

    Returns an empty list if the dataset is missing or malformed so callers
    can degrade gracefully without crashing or inventing destinations.
    """
    try:
        rows = load_dataset("destinations", data_dir=data_dir)
    except (ValueError, FileNotFoundError):
        return []

    active: list[dict[str, str]] = []
    for row in rows:
        try:
            if parse_bool(row.get("is_active", "false"), "is_active"):
                if row.get("destination_name", "").strip():
                    active.append(row)
        except ValueError:
            continue
    return active


def get_active_destination_names(data_dir: Path | str | None = None) -> list[str]:
    """Return ordered active destination names loaded dynamically from destinations.csv."""
    seen: set[str] = set()
    names: list[str] = []
    for row in get_active_destinations(data_dir=data_dir):
        name = row.get("destination_name", "").strip()
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            names.append(name)
    return names


def match_active_destination(
    name: str,
    data_dir: Path | str | None = None,
) -> dict[str, str] | None:
    """Case-insensitive exact match of a destination name or ID against active records."""
    needle = (name or "").strip().lower()
    if not needle:
        return None
    for row in get_active_destinations(data_dir=data_dir):
        if (
            row.get("destination_id", "").strip().lower() == needle
            or row.get("destination_name", "").strip().lower() == needle
        ):
            return row
    return None


def find_destination_in_text(
    text: str,
    data_dir: Path | str | None = None,
) -> dict[str, str] | None:
    """Find the longest active destination name mentioned in free text."""
    clean = text or ""
    if not clean.strip():
        return None
    active = get_active_destinations(data_dir=data_dir)
    if not active:
        return None
    # Sort longest-first so multi-word destination names take precedence
    ordered = sorted(
        active,
        key=lambda r: len(r.get("destination_name", "").strip()),
        reverse=True,
    )
    for row in ordered:
        dest_name = row.get("destination_name", "").strip()
        if not dest_name:
            continue
        if re.search(rf"(?<!\w){re.escape(dest_name)}(?!\w)", clean, re.I):
            return row
    return None


def suggest_close_destinations(
    candidate: str,
    data_dir: Path | str | None = None,
    *,
    cutoff: float = 0.72,
    max_matches: int = 3,
) -> list[str]:
    """Return close spelling matches among active destinations without auto-replacing."""
    cleaned = (candidate or "").strip()
    if len(cleaned) < 3:
        return []
    names = get_active_destination_names(data_dir=data_dir)
    if not names:
        return []
    if any(n.lower() == cleaned.lower() for n in names):
        return []
    lower_map = {n.lower(): n for n in names}
    raw_matches = difflib.get_close_matches(
        cleaned.lower(),
        list(lower_map.keys()),
        n=max_matches,
        cutoff=cutoff,
    )
    return [lower_map[m] for m in raw_matches]


def resolve_destination(
    destination: str,
    data_dir: Path | str | None = None,
) -> tuple[dict[str, str] | None, str | None]:
    """Resolve a destination ID or name against destinations.csv."""
    if not isinstance(destination, str) or not destination.strip():
        return None, "Destination must be a non-empty destination ID or name."

    query = destination.strip().lower()
    rows = load_dataset("destinations", data_dir=data_dir)

    for row in rows:
        if row.get("destination_id", "").lower() == query:
            if not parse_bool(row.get("is_active", "false"), "is_active"):
                return None, f"Destination '{row['destination_id']}' ({row.get('destination_name', '')}) is inactive."
            return row, None

    for row in rows:
        if row.get("destination_name", "").lower() == query:
            if not parse_bool(row.get("is_active", "false"), "is_active"):
                return None, f"Destination '{row['destination_id']}' ({row.get('destination_name', '')}) is inactive."
            return row, None

    return None, f"Destination '{destination.strip()}' was not found in destinations catalog."


def lookup_by_id(
    dataset_name: str,
    record_id: str,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Look up a single record from an approved CSV dataset by its primary key."""
    if not isinstance(record_id, str) or not record_id.strip():
        return {
            "status": "error",
            "dataset": dataset_name,
            "record_id": record_id,
            "record": None,
            "error": "Record identifier must be a non-empty string.",
            "message": "Provide a valid non-empty record identifier.",
        }

    try:
        rows = load_dataset(dataset_name, data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "dataset": dataset_name,
            "record_id": record_id.strip(),
            "record": None,
            "error": str(exc),
            "message": str(exc),
        }

    pk_col = APPROVED_DATASETS[dataset_name.strip()]["primary_key"]
    target_id = record_id.strip().lower()

    matches = [row for row in rows if row.get(pk_col, "").strip().lower() == target_id]
    if len(matches) > 1:
        return {
            "status": "error",
            "dataset": dataset_name.strip(),
            "primary_key": pk_col,
            "record_id": record_id.strip(),
            "record": None,
            "error": f"Duplicate primary key '{record_id.strip()}' found in '{dataset_name.strip()}'.",
            "message": f"Multiple records share {pk_col}='{record_id.strip()}' in '{dataset_name.strip()}'.",
        }
    if len(matches) == 1:
        row = matches[0]
        return {
            "status": "ok",
            "dataset": dataset_name.strip(),
            "primary_key": pk_col,
            "record_id": row[pk_col],
            "record": sanitize_record(dataset_name, row),
            "error": None,
            "message": f"Record '{row[pk_col]}' found in '{dataset_name.strip()}'.",
        }

    return {
        "status": "not_found",
        "dataset": dataset_name.strip(),
        "primary_key": pk_col,
        "record_id": record_id.strip(),
        "record": None,
        "error": None,
        "message": f"No record with {pk_col}='{record_id.strip()}' found in '{dataset_name.strip()}'.",
    }


def lookup_destination(
    query: str,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Look up destination records by destination_id or destination_name."""
    if not isinstance(query, str) or not query.strip():
        return {
            "status": "error",
            "query": query,
            "count": 0,
            "results": [],
            "error": "Destination query must be a non-empty string.",
            "message": "Provide a destination ID or destination name.",
        }

    try:
        rows = load_dataset("destinations", data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "query": query.strip(),
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    needle = query.strip().lower()
    exact_matches = [
        row
        for row in rows
        if row.get("destination_id", "").lower() == needle
        or row.get("destination_name", "").lower() == needle
    ]
    matches = exact_matches or [
        row
        for row in rows
        if needle in row.get("destination_id", "").lower()
        or needle in row.get("destination_name", "").lower()
    ]

    if not matches:
        return {
            "status": "not_found",
            "query": query.strip(),
            "count": 0,
            "results": [],
            "error": None,
            "message": f"No destination matching '{query.strip()}' found.",
        }

    return {
        "status": "ok",
        "query": query.strip(),
        "count": len(matches),
        "results": matches,
        "error": None,
        "message": f"Found {len(matches)} matching destination(s).",
    }


@tool
def database_lookup(dataset_name: str, record_id: str) -> str:
    """Look up a single record by its primary key from an approved CSV dataset.

    Allowed dataset names: destinations, trip_requests, hotel_rates,
    transport_rates, sightseeing, pricing_rules, quotations, itinerary.
    Returns a JSON string containing the structured lookup result.
    """
    result = lookup_by_id(dataset_name=dataset_name, record_id=record_id)
    return json.dumps(result, ensure_ascii=False)
