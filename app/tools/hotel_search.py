"""Deterministic hotel rate search tool backed by synthetic CSV catalogs.

Searches hotel_rates.csv (joined via destinations.csv) using DATA_SCHEMA.md
column names. Does not claim real-world room availability and does not compute
final package pricing.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal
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

AVAILABILITY_NOTICE = (
    "Rates are retrieved from a synthetic catalog and do not guarantee actual room availability."
)


def search_hotel_rates_data(
    destination: str,
    check_in: str,
    check_out: str,
    adults: int,
    children: int = 0,
    hotel_category: str | None = None,
    min_price: float | Decimal | None = None,
    max_price: float | Decimal | None = None,
    currency: str = "INR",
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Search active, valid hotel rate records matching the travel criteria."""
    try:
        start = parse_iso_date(check_in, "check_in")
        end = parse_iso_date(check_out, "check_out")
        if end <= start:
            raise ValueError(
                f"check_out ({end.isoformat()}) must be after check_in ({start.isoformat()})."
            )
        nights = (end - start).days

        if not isinstance(adults, int) or isinstance(adults, bool) or adults < 1:
            raise ValueError("adults must be an integer greater than or equal to 1.")
        if not isinstance(children, int) or isinstance(children, bool) or children < 0:
            raise ValueError("children must be an integer greater than or equal to 0.")
        total_travellers = adults + children

        norm_currency = validate_currency(currency)

        min_p = Decimal(str(min_price)) if min_price is not None else None
        max_p = Decimal(str(max_price)) if max_price is not None else None
        if min_p is not None and min_p < 0:
            raise ValueError("min_price cannot be negative.")
        if max_p is not None and max_p < 0:
            raise ValueError("max_price cannot be negative.")
        if min_p is not None and max_p is not None and min_p > max_p:
            raise ValueError("min_price cannot exceed max_price.")
    except ValueError as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "check_in": check_in,
            "check_out": check_out,
            "nights": None,
            "adults": adults,
            "children": children,
            "total_travellers": None,
            "currency": currency,
            "availability_notice": AVAILABILITY_NOTICE,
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
            "check_in": start.isoformat(),
            "check_out": end.isoformat(),
            "nights": nights,
            "adults": adults,
            "children": children,
            "total_travellers": total_travellers,
            "currency": norm_currency,
            "availability_notice": AVAILABILITY_NOTICE,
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
            "check_in": start.isoformat(),
            "check_out": end.isoformat(),
            "nights": nights,
            "adults": adults,
            "children": children,
            "total_travellers": total_travellers,
            "currency": norm_currency,
            "availability_notice": AVAILABILITY_NOTICE,
            "count": 0,
            "results": [],
            "error": None,
            "message": dest_err or "Destination not found.",
        }

    dest_id = dest_row["destination_id"]
    dest_name = dest_row["destination_name"]

    try:
        rate_rows = load_dataset("hotel_rates", data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "check_in": start.isoformat(),
            "check_out": end.isoformat(),
            "nights": nights,
            "adults": adults,
            "children": children,
            "total_travellers": total_travellers,
            "currency": norm_currency,
            "availability_notice": AVAILABILITY_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    category_filter = hotel_category.strip().lower() if hotel_category and hotel_category.strip() else None
    matches: list[dict[str, Any]] = []

    for row in rate_rows:
        if row.get("destination_id", "").strip().lower() != dest_id.lower():
            continue

        try:
            is_active = parse_bool(row.get("is_active", ""), "is_active")
            if not is_active:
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

            row_category = row.get("hotel_category", "").strip()
            if category_filter and row_category.lower() != category_filter:
                continue

            max_occ = parse_int(row.get("max_occupancy", ""), "max_occupancy")
            if max_occ is None or max_occ < 1:
                continue

            rate_per_night = parse_decimal(row.get("rate_per_night", ""), "rate_per_night")
            if rate_per_night is None or rate_per_night < 0:
                continue
        except ValueError:
            # Skip malformed catalog rows instead of fabricating values
            continue

        if min_p is not None and rate_per_night < min_p:
            continue
        if max_p is not None and rate_per_night > max_p:
            continue

        required_rooms = math.ceil(total_travellers / max_occ)

        matches.append(
            {
                "hotel_rate_id": row["hotel_rate_id"],
                "hotel_id": row["hotel_id"],
                "hotel_name": row["hotel_name"],
                "destination_id": row["destination_id"],
                "hotel_category": row_category,
                "room_type": row["room_type"],
                "max_occupancy": max_occ,
                "required_rooms": required_rooms,
                "rate_per_night": float(rate_per_night),
                "meal_plan": row["meal_plan"],
                "valid_from": valid_from.isoformat(),
                "valid_to": valid_to.isoformat(),
                "currency": row_currency,
                "rate_source": row["rate_source"],
                "is_active": True,
            }
        )

    matches.sort(key=lambda item: (item["rate_per_night"], item["hotel_rate_id"]))

    if not matches:
        reason = (
            f"No active hotel rates found for '{dest_name}' ({dest_id}) "
            f"covering {start.isoformat()} to {end.isoformat()} in {norm_currency}"
        )
        if hotel_category:
            reason += f" for category '{hotel_category.strip()}'"
        if min_p is not None or max_p is not None:
            reason += " within the specified price range"
        reason += "."
        return {
            "status": "empty",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "check_in": start.isoformat(),
            "check_out": end.isoformat(),
            "nights": nights,
            "adults": adults,
            "children": children,
            "total_travellers": total_travellers,
            "currency": norm_currency,
            "availability_notice": AVAILABILITY_NOTICE,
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
        "check_in": start.isoformat(),
        "check_out": end.isoformat(),
        "nights": nights,
        "adults": adults,
        "children": children,
        "total_travellers": total_travellers,
        "currency": norm_currency,
        "availability_notice": AVAILABILITY_NOTICE,
        "count": len(matches),
        "results": matches,
        "error": None,
        "message": f"Found {len(matches)} matching hotel rate(s) for '{dest_name}'.",
    }


def list_hotels_catalog_data(
    destination: str,
    hotel_category: str | None = None,
    currency: str = "INR",
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """List active hotel catalog entries for a destination without requiring travel dates.

    Clearly marks results as synthetic catalog entries whose validity and room
    availability still require travel dates and occupancy.
    """
    try:
        norm_currency = validate_currency(currency)
    except ValueError as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": None,
            "destination_name": None,
            "currency": currency,
            "availability_notice": AVAILABILITY_NOTICE,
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
            "availability_notice": AVAILABILITY_NOTICE,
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
            "availability_notice": AVAILABILITY_NOTICE,
            "count": 0,
            "results": [],
            "error": None,
            "message": dest_err or "Destination not found.",
        }

    dest_id = dest_row["destination_id"]
    dest_name = dest_row["destination_name"]

    try:
        rate_rows = load_dataset("hotel_rates", data_dir=data_dir)
    except (ValueError, FileNotFoundError) as exc:
        return {
            "status": "error",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "currency": norm_currency,
            "availability_notice": AVAILABILITY_NOTICE,
            "count": 0,
            "results": [],
            "error": str(exc),
            "message": str(exc),
        }

    category_filter = hotel_category.strip().lower() if hotel_category and hotel_category.strip() else None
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
            row_category = row.get("hotel_category", "").strip()
            if category_filter and row_category.lower() != category_filter:
                continue
            max_occ = parse_int(row.get("max_occupancy", ""), "max_occupancy")
            if max_occ is None or max_occ < 1:
                continue
            rate_per_night = parse_decimal(row.get("rate_per_night", ""), "rate_per_night")
            if rate_per_night is None or rate_per_night < 0:
                continue
            valid_from = parse_iso_date(row.get("valid_from", ""), "valid_from")
            valid_to = parse_iso_date(row.get("valid_to", ""), "valid_to")
            if valid_to < valid_from:
                continue
        except ValueError:
            continue

        matches.append(
            {
                "hotel_rate_id": row["hotel_rate_id"],
                "hotel_id": row["hotel_id"],
                "hotel_name": row["hotel_name"],
                "destination_id": row["destination_id"],
                "hotel_category": row_category,
                "room_type": row["room_type"],
                "max_occupancy": max_occ,
                "rate_per_night": float(rate_per_night),
                "meal_plan": row["meal_plan"],
                "valid_from": valid_from.isoformat(),
                "valid_to": valid_to.isoformat(),
                "currency": row_currency,
                "rate_source": row["rate_source"],
                "is_active": True,
            }
        )

    matches.sort(key=lambda item: (item["hotel_category"], item["rate_per_night"], item["hotel_rate_id"]))

    if not matches:
        reason = f"No active hotel catalog entries found for '{dest_name}' ({dest_id})"
        if hotel_category:
            reason += f" for category '{hotel_category.strip()}'"
        reason += "."
        return {
            "status": "empty",
            "destination": destination,
            "destination_id": dest_id,
            "destination_name": dest_name,
            "currency": norm_currency,
            "availability_notice": AVAILABILITY_NOTICE,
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
        "availability_notice": AVAILABILITY_NOTICE,
        "count": len(matches),
        "results": matches,
        "error": None,
        "message": f"Found {len(matches)} hotel catalog option(s) for '{dest_name}'.",
    }


@tool
def search_hotel_rates(
    destination: str,
    check_in: str,
    check_out: str,
    adults: int,
    children: int = 0,
    hotel_category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    currency: str = "INR",
) -> str:
    """Search active, valid hotel rates from the catalog for a trip.

    Returns JSON with matching rate records, calculated required room counts,
    rate source metadata, and a synthetic-data availability notice.
    """
    result = search_hotel_rates_data(
        destination=destination,
        check_in=check_in,
        check_out=check_out,
        adults=adults,
        children=children,
        hotel_category=hotel_category,
        min_price=min_price,
        max_price=max_price,
        currency=currency,
    )
    return json.dumps(result, ensure_ascii=False)
