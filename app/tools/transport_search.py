"""Deterministic transportation rate search tool backed by synthetic CSV catalogs.

Searches transport_rates.csv (joined via destinations.csv) using DATA_SCHEMA.md
column names. Returns original rate fields without inventing rates or
calculating the final package price.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from app.tools.database_lookup import (
    load_dataset,
    parse_bool,
    parse_decimal,
    parse_int,
    parse_iso_date,
    resolve_destination,
    validate_currency,
)

PRICING_NOTICE = (
    "Original catalog rates returned. Final package pricing must be calculated "
    "by the deterministic pricing engine."
)


def search_transport_rates_data(
    destination: str,
    travellers: int,
    start_date: str,
    end_date: str,
    vehicle_type: str | None = None,
    ac_required: bool | None = None,
    duration_days: int | None = None,
    currency: str = "INR",
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Search active, valid transport rate records matching passenger capacity and dates."""
    try:
        start = parse_iso_date(start_date, "start_date")
        end = parse_iso_date(end_date, "end_date")
        if end < start:
            raise ValueError(
                f"end_date ({end.isoformat()}) cannot precede start_date ({start.isoformat()})."
            )
        computed_days = (end - start).days + 1

        if duration_days is not None:
            if not isinstance(duration_days, int) or isinstance(duration_days, bool) or duration_days < 1:
                raise ValueError("duration_days must be an integer greater than or equal to 1.")
            if duration_days != computed_days:
                raise ValueError(
                    f"duration_days ({duration_days}) does not match travel dates ({computed_days} days)."
                )
        else:
            duration_days = computed_days

        if not isinstance(travellers, int) or isinstance(travellers, bool) or travellers < 1:
            raise ValueError("travellers must be an integer greater than or equal to 1.")

        norm_currency = validate_currency(currency)
    except ValueError as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "start_date": start_date,
            "end_date": end_date,
            "duration_days": duration_days,
            "travellers": travellers,
            "currency": currency,
            "pricing_notice": PRICING_NOTICE,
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
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "duration_days": duration_days,
            "travellers": travellers,
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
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
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "duration_days": duration_days,
            "travellers": travellers,
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
            "count": 0,
            "results": [],
            "error": None,
            "message": dest_err or "Destination not found.",
        }

    dest_id = dest_row["destination_id"]
    dest_name = dest_row["destination_name"]

    try:
        rate_rows = load_dataset("transport_rates", data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "duration_days": duration_days,
            "travellers": travellers,
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    type_filter = vehicle_type.strip().lower() if vehicle_type and vehicle_type.strip() else None
    matches: list[dict[str, Any]] = []

    for row in rate_rows:
        if row.get("destination_id", "").strip().lower() != dest_id.lower():
            continue

        try:
            if not parse_bool(row.get("is_active", ""), "is_active"):
                continue

            valid_from = parse_iso_date(row.get("valid_from", ""), "valid_from")
            valid_to = parse_iso_date(row.get("valid_to", ""), "valid_to")
            if valid_to < valid_from:
                continue
            if not (valid_from <= start and valid_to >= end):
                continue

            row_currency = validate_currency(row.get("currency", ""))
            if row_currency != norm_currency:
                continue

            seating_capacity = parse_int(row.get("seating_capacity", ""), "seating_capacity")
            if seating_capacity is None or seating_capacity < 1 or seating_capacity < travellers:
                continue

            row_vehicle_type = row.get("vehicle_type", "").strip()
            if type_filter and row_vehicle_type.lower() != type_filter:
                continue

            ac_available = parse_bool(row.get("ac_available", ""), "ac_available")
            if ac_required is not None and ac_available != ac_required:
                continue

            rate_per_day = parse_decimal(row.get("rate_per_day", ""), "rate_per_day", allow_null=True)
            rate_per_km = parse_decimal(row.get("rate_per_km", ""), "rate_per_km", allow_null=True)
            included_km = parse_int(row.get("included_km_per_day", ""), "included_km_per_day", allow_null=True)
            extra_km_rate = parse_decimal(row.get("extra_km_rate", ""), "extra_km_rate", allow_null=True)
            driver_allowance = parse_decimal(row.get("driver_allowance", ""), "driver_allowance", allow_null=True)

            if any(v is not None and v < 0 for v in (rate_per_day, rate_per_km, extra_km_rate, driver_allowance)):
                continue
            if included_km is not None and included_km < 0:
                continue
        except ValueError:
            continue

        matches.append(
            {
                "transport_rate_id": row["transport_rate_id"],
                "vehicle_id": row["vehicle_id"],
                "destination_id": row["destination_id"],
                "vehicle_type": row_vehicle_type,
                "seating_capacity": seating_capacity,
                "rate_type": row["rate_type"],
                "rate_per_day": float(rate_per_day) if rate_per_day is not None else None,
                "rate_per_km": float(rate_per_km) if rate_per_km is not None else None,
                "included_km_per_day": included_km,
                "extra_km_rate": float(extra_km_rate) if extra_km_rate is not None else None,
                "driver_allowance": float(driver_allowance) if driver_allowance is not None else None,
                "ac_available": ac_available,
                "valid_from": valid_from.isoformat(),
                "valid_to": valid_to.isoformat(),
                "currency": row_currency,
                "rate_source": row["rate_source"],
                "is_active": True,
            }
        )

    matches.sort(key=lambda item: (item["seating_capacity"], item["transport_rate_id"]))

    if not matches:
        reason = (
            f"No active transport rates found for '{dest_name}' ({dest_id}) "
            f"accommodating {travellers} traveller(s) from {start.isoformat()} to {end.isoformat()}"
        )
        if vehicle_type:
            reason += f" for vehicle type '{vehicle_type.strip()}'"
        if ac_required is not None:
            reason += f" with AC={'required' if ac_required else 'not required'}"
        reason += "."
        return {
            "status": "empty",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "duration_days": duration_days,
            "travellers": travellers,
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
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
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "duration_days": duration_days,
        "travellers": travellers,
        "currency": norm_currency,
        "pricing_notice": PRICING_NOTICE,
        "count": len(matches),
        "results": matches,
        "error": None,
        "message": f"Found {len(matches)} matching transport rate(s) for '{dest_name}'.",
    }


def list_transport_catalog_data(
    destination: str,
    vehicle_type: str | None = None,
    ac_required: bool | None = None,
    travellers: int | None = None,
    currency: str = "INR",
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """List active transport catalog entries for a destination without requiring travel dates."""
    try:
        norm_currency = validate_currency(currency)
        if travellers is not None and (not isinstance(travellers, int) or isinstance(travellers, bool) or travellers < 1):
            raise ValueError("travellers must be an integer greater than or equal to 1.")
    except ValueError as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "currency": currency,
            "pricing_notice": PRICING_NOTICE,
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
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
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
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
            "count": 0,
            "results": [],
            "error": None,
            "message": dest_err or "Destination not found.",
        }

    dest_id = dest_row["destination_id"]
    dest_name = dest_row["destination_name"]

    try:
        rate_rows = load_dataset("transport_rates", data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    type_filter = vehicle_type.strip().lower() if vehicle_type and vehicle_type.strip() else None
    matches: list[dict[str, Any]] = []

    for row in rate_rows:
        if row.get("destination_id", "").strip().lower() != dest_id.lower():
            continue
        try:
            if not parse_bool(row.get("is_active", ""), "is_active"):
                continue
            row_currency = validate_currency(row.get("currency", ""))
            if row_currency != norm_currency:
                continue
            seating_capacity = parse_int(row.get("seating_capacity", ""), "seating_capacity")
            if seating_capacity is None or seating_capacity < 1:
                continue
            if travellers is not None and seating_capacity < travellers:
                continue
            row_vehicle_type = row.get("vehicle_type", "").strip()
            if type_filter and row_vehicle_type.lower() != type_filter:
                continue
            ac_available = parse_bool(row.get("ac_available", ""), "ac_available")
            if ac_required is not None and ac_available != ac_required:
                continue
            rate_per_day = parse_decimal(row.get("rate_per_day", ""), "rate_per_day", allow_null=True)
            driver_allowance = parse_decimal(row.get("driver_allowance", ""), "driver_allowance", allow_null=True)
            included_km = parse_int(row.get("included_km_per_day", ""), "included_km_per_day", allow_null=True)
            extra_km_rate = parse_decimal(row.get("extra_km_rate", ""), "extra_km_rate", allow_null=True)
            valid_from = parse_iso_date(row.get("valid_from", ""), "valid_from")
            valid_to = parse_iso_date(row.get("valid_to", ""), "valid_to")
            if valid_to < valid_from:
                continue
        except ValueError:
            continue

        matches.append(
            {
                "transport_rate_id": row["transport_rate_id"],
                "vehicle_id": row["vehicle_id"],
                "destination_id": row["destination_id"],
                "vehicle_type": row_vehicle_type,
                "seating_capacity": seating_capacity,
                "rate_type": row["rate_type"],
                "rate_per_day": float(rate_per_day) if rate_per_day is not None else None,
                "included_km_per_day": included_km,
                "extra_km_rate": float(extra_km_rate) if extra_km_rate is not None else None,
                "driver_allowance": float(driver_allowance) if driver_allowance is not None else None,
                "ac_available": ac_available,
                "valid_from": valid_from.isoformat(),
                "valid_to": valid_to.isoformat(),
                "currency": row_currency,
                "rate_source": row["rate_source"],
                "is_active": True,
            }
        )

    matches.sort(key=lambda item: (item["seating_capacity"], item["transport_rate_id"]))

    if not matches:
        reason = f"No active transport catalog entries found for '{dest_name}' ({dest_id})"
        if vehicle_type:
            reason += f" for vehicle type '{vehicle_type.strip()}'"
        if travellers is not None:
            reason += f" seating at least {travellers} traveller(s)"
        reason += "."
        return {
            "status": "empty",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "currency": norm_currency,
            "pricing_notice": PRICING_NOTICE,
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
        "currency": norm_currency,
        "pricing_notice": PRICING_NOTICE,
        "count": len(matches),
        "results": matches,
        "error": None,
        "message": f"Found {len(matches)} transport catalog option(s) for '{dest_name}'.",
    }


@tool
def search_transport_rates(
    destination: str,
    travellers: int,
    start_date: str,
    end_date: str,
    vehicle_type: str | None = None,
    ac_required: bool | None = None,
    duration_days: int | None = None,
    currency: str = "INR",
) -> str:
    """Search active, valid transportation rates from the catalog.

    Returns original rate fields (daily, per-km, driver allowance, extra km
    charges) as JSON without calculating the final package price.
    """
    result = search_transport_rates_data(
        destination=destination,
        travellers=travellers,
        start_date=start_date,
        end_date=end_date,
        vehicle_type=vehicle_type,
        ac_required=ac_required,
        duration_days=duration_days,
        currency=currency,
    )
    return json.dumps(result, ensure_ascii=False)
