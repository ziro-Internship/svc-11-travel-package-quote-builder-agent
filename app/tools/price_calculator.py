"""Deterministic package pricing engine and LangChain tool.

All financial calculations use Python Decimal with ROUND_HALF_UP rounding and
authoritative rate/rule records loaded via the Day 6 lookup utilities.
The LLM must never calculate or invent package prices.
"""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from app.tools.database_lookup import (
    lookup_by_id,
    parse_bool,
    parse_decimal,
    parse_int,
    parse_iso_date,
    validate_currency,
)

SUPPORTED_CURRENCIES = frozenset({"INR"})
EXPECTED_GST_RATE = Decimal("5")
ALLOWED_GST_BASES = {
    "subtotal + markup": "subtotal_plus_markup",
    "subtotal+markup": "subtotal_plus_markup",
    "subtotal_plus_markup": "subtotal_plus_markup",
    "subtotal": "subtotal",
}
ALLOWED_MARKUP_TYPES = {"percentage", "fixed"}


def _to_decimal(value: Any, field_name: str) -> Decimal:
    """Convert numeric input to Decimal strictly, rejecting booleans and invalid values."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Invalid numeric value for '{field_name}': {value!r}.")
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for '{field_name}': {value!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite numeric value for '{field_name}': {value!r}.")
    return dec


def _quantize(amount: Decimal, precision: int = 2) -> Decimal:
    """Round a Decimal consistently using ROUND_HALF_UP."""
    quant = Decimal("1") if precision == 0 else Decimal(f"1.{'0' * precision}")
    return amount.quantize(quant, rounding=ROUND_HALF_UP)


def _format_money(amount: Decimal, precision: int = 2) -> str:
    """Format a quantized Decimal as a fixed-precision string for JSON serialization."""
    return f"{_quantize(amount, precision):.{precision}f}"


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"'{field_name}' must be an integer >= 1, got {value!r}.")
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"'{field_name}' must be an integer >= 0, got {value!r}.")
    return value


def _error_response(message: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "error",
        "error": message,
        "message": message,
        "pricing_breakdown": None,
        "currency": extra.pop("currency", "INR"),
    }
    payload.update(extra)
    return payload


def _validate_record_dates(record: dict[str, str], check_date: str | None, start_col: str, end_col: str, label: str) -> None:
    valid_from = parse_iso_date(record.get(start_col, ""), f"{label}.{start_col}")
    valid_to = parse_iso_date(record.get(end_col, ""), f"{label}.{end_col}")
    if valid_to < valid_from:
        raise ValueError(f"{label} validity range is invalid: {valid_from} to {valid_to}.")
    if check_date:
        target = parse_iso_date(check_date, "travel_date")
        if not (valid_from <= target <= valid_to):
            raise ValueError(
                f"{label} is not valid on {target.isoformat()} "
                f"(valid {valid_from.isoformat()} to {valid_to.isoformat()})."
            )


def _normalize_additional_expenses(
    additional_cost: Decimal | int | float | str | None = None,
    additional_expenses: list[dict[str, Any]] | None = None,
) -> tuple[Decimal, list[dict[str, str]]]:
    """Validate and sum additional expenses from either a scalar or structured line items."""
    items: list[dict[str, str]] = []
    total = Decimal("0")

    if additional_cost is not None:
        scalar = _to_decimal(additional_cost, "additional_cost")
        if scalar < 0:
            raise ValueError("additional_cost cannot be negative.")
        if scalar > 0:
            total += scalar
            items.append({"description": "Additional expenses", "amount": _format_money(scalar)})

    if additional_expenses:
        for idx, item in enumerate(additional_expenses):
            if not isinstance(item, dict):
                raise ValueError(f"additional_expenses[{idx}] must be an object with 'description' and 'amount'.")
            desc = str(item.get("description", "")).strip()
            if not desc:
                raise ValueError(f"additional_expenses[{idx}] is missing a description.")
            amount = _to_decimal(item.get("amount"), f"additional_expenses[{idx}].amount")
            if amount < 0:
                raise ValueError(f"additional_expenses[{idx}].amount cannot be negative.")
            total += amount
            items.append({"description": desc, "amount": _format_money(amount)})

    return total, items


def calc_package_price_data(
    hotel_rate_id: str,
    transport_rate_id: str,
    rule_id: str,
    rooms: int,
    nights: int,
    transport_days: int,
    adults: int,
    children: int = 0,
    attraction_ids: list[str] | None = None,
    additional_cost: Decimal | int | float | str = 0,
    additional_expenses: list[dict[str, Any]] | None = None,
    total_km: Decimal | int | float | str | None = None,
    travel_date: str | None = None,
    currency: str = "INR",
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically calculate a complete travel package pricing breakdown.

    Preserves all authoritative rate IDs and source metadata and serializes
    monetary values as fixed-precision decimal strings.
    """
    try:
        req_currency = validate_currency(currency)
        if req_currency not in SUPPORTED_CURRENCIES:
            raise ValueError(
                f"Unsupported currency '{req_currency}'. "
                f"Supported currencies: {', '.join(sorted(SUPPORTED_CURRENCIES))}."
            )

        rooms_int = _require_positive_int(rooms, "rooms")
        nights_int = _require_positive_int(nights, "nights")
        days_int = _require_positive_int(transport_days, "transport_days")
        adults_int = _require_positive_int(adults, "adults")
        children_int = _require_non_negative_int(children, "children")
        total_km_dec = _to_decimal(total_km, "total_km") if total_km is not None else None
        if total_km_dec is not None and total_km_dec < 0:
            raise ValueError("total_km cannot be negative.")

        add_total, add_items = _normalize_additional_expenses(additional_cost, additional_expenses)
    except ValueError as exc:
        return _error_response(str(exc), currency=currency)

    # 1. Authoritative hotel rate lookup & validation
    hotel_lookup = lookup_by_id("hotel_rates", hotel_rate_id, data_dir=data_dir)
    if hotel_lookup["status"] != "ok" or not hotel_lookup["record"]:
        return _error_response(
            f"Hotel rate '{hotel_rate_id}' could not be retrieved: {hotel_lookup['message']}",
            currency=req_currency,
        )
    hotel = hotel_lookup["record"]
    try:
        if not parse_bool(hotel.get("is_active", ""), "hotel.is_active"):
            raise ValueError(f"Hotel rate '{hotel['hotel_rate_id']}' is inactive.")
        hotel_currency = validate_currency(hotel.get("currency", ""))
        if hotel_currency not in SUPPORTED_CURRENCIES or hotel_currency != req_currency:
            raise ValueError(f"Unsupported or mismatched hotel currency: '{hotel_currency}'.")
        _validate_record_dates(hotel, travel_date, "valid_from", "valid_to", f"Hotel rate '{hotel['hotel_rate_id']}'")
        rate_per_night = parse_decimal(hotel.get("rate_per_night"), "rate_per_night")
        if rate_per_night is None or rate_per_night < 0:
            raise ValueError(f"Invalid hotel rate_per_night for '{hotel['hotel_rate_id']}': {rate_per_night}.")
    except ValueError as exc:
        return _error_response(str(exc), currency=req_currency)

    # 2. Authoritative transport rate lookup & validation
    transport_lookup = lookup_by_id("transport_rates", transport_rate_id, data_dir=data_dir)
    if transport_lookup["status"] != "ok" or not transport_lookup["record"]:
        return _error_response(
            f"Transport rate '{transport_rate_id}' could not be retrieved: {transport_lookup['message']}",
            currency=req_currency,
        )
    transport = transport_lookup["record"]
    try:
        if not parse_bool(transport.get("is_active", ""), "transport.is_active"):
            raise ValueError(f"Transport rate '{transport['transport_rate_id']}' is inactive.")
        transport_currency = validate_currency(transport.get("currency", ""))
        if transport_currency not in SUPPORTED_CURRENCIES or transport_currency != req_currency:
            raise ValueError(f"Unsupported or mismatched transport currency: '{transport_currency}'.")
        _validate_record_dates(
            transport, travel_date, "valid_from", "valid_to", f"Transport rate '{transport['transport_rate_id']}'"
        )

        rate_type_raw = transport.get("rate_type", "").strip()
        rate_type_norm = rate_type_raw.lower().replace("-", " ").replace("_", " ")
        rate_per_day = parse_decimal(transport.get("rate_per_day"), "rate_per_day", allow_null=True)
        rate_per_km = parse_decimal(transport.get("rate_per_km"), "rate_per_km", allow_null=True)
        included_km_per_day = parse_int(transport.get("included_km_per_day"), "included_km_per_day", allow_null=True)
        extra_km_rate = parse_decimal(transport.get("extra_km_rate"), "extra_km_rate", allow_null=True)
        driver_allowance = parse_decimal(transport.get("driver_allowance"), "driver_allowance", allow_null=True) or Decimal("0")

        for field_label, val in (
            ("rate_per_day", rate_per_day),
            ("rate_per_km", rate_per_km),
            ("extra_km_rate", extra_km_rate),
            ("driver_allowance", driver_allowance),
        ):
            if val is not None and val < 0:
                raise ValueError(f"Negative transport {field_label} for '{transport['transport_rate_id']}': {val}.")
        if included_km_per_day is not None and included_km_per_day < 0:
            raise ValueError(f"Negative included_km_per_day for '{transport['transport_rate_id']}'.")
    except ValueError as exc:
        return _error_response(str(exc), currency=req_currency)

    # 3. Authoritative pricing rule lookup & validation
    rule_lookup = lookup_by_id("pricing_rules", rule_id, data_dir=data_dir)
    if rule_lookup["status"] != "ok" or not rule_lookup["record"]:
        return _error_response(
            f"Pricing rule '{rule_id}' is missing or could not be retrieved: {rule_lookup['message']}",
            currency=req_currency,
        )
    rule = rule_lookup["record"]
    try:
        if not parse_bool(rule.get("is_active", ""), "rule.is_active"):
            raise ValueError(f"Pricing rule '{rule['rule_id']}' is inactive.")
        rule_currency = validate_currency(rule.get("currency", ""))
        if rule_currency not in SUPPORTED_CURRENCIES or rule_currency != req_currency:
            raise ValueError(f"Unsupported or mismatched pricing rule currency: '{rule_currency}'.")
        _validate_record_dates(rule, travel_date, "effective_from", "effective_to", f"Pricing rule '{rule['rule_id']}'")

        markup_type_raw = rule.get("markup_type", "").strip()
        markup_type_norm = markup_type_raw.lower()
        if not markup_type_norm or markup_type_norm not in ALLOWED_MARKUP_TYPES:
            raise ValueError(
                f"Pricing rule '{rule['rule_id']}' has missing or invalid markup_type: {markup_type_raw!r}. "
                "Expected 'Percentage' or 'Fixed'."
            )
        markup_value = parse_decimal(rule.get("markup_value"), "markup_value")
        if markup_value is None or markup_value < 0:
            raise ValueError(f"Pricing rule '{rule['rule_id']}' has invalid markup_value: {markup_value}.")

        gst_percentage = parse_decimal(rule.get("gst_percentage"), "gst_percentage")
        if gst_percentage is None or gst_percentage < 0:
            raise ValueError(f"Pricing rule '{rule['rule_id']}' is missing a valid gst_percentage.")
        if gst_percentage != EXPECTED_GST_RATE:
            raise ValueError(
                f"Pricing rule '{rule['rule_id']}' gst_percentage ({gst_percentage}%) does not match "
                f"the project-defined {EXPECTED_GST_RATE}% GST rule."
            )

        gst_base_raw = rule.get("gst_base", "").strip()
        gst_base_key = ALLOWED_GST_BASES.get(gst_base_raw.lower())
        if not gst_base_key:
            raise ValueError(
                f"Pricing rule '{rule['rule_id']}' has unconfirmed or missing gst_base: {gst_base_raw!r}. "
                "Expected 'Subtotal + Markup' or 'Subtotal'."
            )

        rounding_precision = parse_int(rule.get("rounding_precision"), "rounding_precision")
        if rounding_precision is None or rounding_precision < 0 or rounding_precision > 4:
            raise ValueError(
                f"Pricing rule '{rule['rule_id']}' has invalid rounding_precision: {rounding_precision}."
            )
    except ValueError as exc:
        return _error_response(str(exc), currency=req_currency)

    # 4. Accommodation calculation
    hotel_cost_raw = Decimal(rooms_int) * Decimal(nights_int) * rate_per_night
    hotel_cost = _quantize(hotel_cost_raw, rounding_precision)

    # 5. Transportation calculation (daily OR per-km, never combined incorrectly)
    extra_km = Decimal("0")
    extra_km_charge = Decimal("0")
    driver_allowance_total = _quantize(driver_allowance * Decimal(days_int), rounding_precision)
    transport_base_cost = Decimal("0")
    included_km_total: int | None = None

    if rate_type_norm in {"per day", "daily"}:
        if rate_per_day is None:
            return _error_response(
                f"Transport rate '{transport['transport_rate_id']}' is Per Day but missing rate_per_day.",
                currency=req_currency,
            )
        transport_base_cost = _quantize(rate_per_day * Decimal(days_int), rounding_precision)
        if included_km_per_day is not None:
            included_km_total = included_km_per_day * days_int
            if total_km_dec is not None and total_km_dec > Decimal(included_km_total):
                extra_km = total_km_dec - Decimal(included_km_total)
                if extra_km_rate is None:
                    return _error_response(
                        f"Extra distance ({extra_km} km) exceeds included {included_km_total} km, "
                        f"but transport rate '{transport['transport_rate_id']}' is missing extra_km_rate.",
                        currency=req_currency,
                    )
                extra_km_charge = _quantize(extra_km * extra_km_rate, rounding_precision)
    elif rate_type_norm in {"per kilometre", "per kilometer", "per km", "km"}:
        if rate_per_km is None:
            return _error_response(
                f"Transport rate '{transport['transport_rate_id']}' is Per Kilometre but missing rate_per_km.",
                currency=req_currency,
            )
        if total_km_dec is None:
            return _error_response(
                f"total_km is required for per-kilometre transport rate '{transport['transport_rate_id']}'.",
                currency=req_currency,
            )
        transport_base_cost = _quantize(total_km_dec * rate_per_km, rounding_precision)
    else:
        return _error_response(
            f"Unsupported transport rate_type '{rate_type_raw}' for '{transport['transport_rate_id']}'.",
            currency=req_currency,
        )

    transport_cost = _quantize(transport_base_cost + driver_allowance_total + extra_km_charge, rounding_precision)

    # 6. Sightseeing calculation
    sightseeing_items: list[dict[str, Any]] = []
    sightseeing_cost = Decimal("0")
    for att_id in attraction_ids or []:
        att_lookup = lookup_by_id("sightseeing", att_id, data_dir=data_dir)
        if att_lookup["status"] != "ok" or not att_lookup["record"]:
            return _error_response(
                f"Sightseeing attraction '{att_id}' could not be retrieved: {att_lookup['message']}",
                currency=req_currency,
            )
        att = att_lookup["record"]
        try:
            if not parse_bool(att.get("is_active", ""), "attraction.is_active"):
                raise ValueError(f"Sightseeing attraction '{att['attraction_id']}' is inactive.")
            fee_adult = parse_decimal(att.get("entry_fee_adult"), "entry_fee_adult", allow_null=True)
            fee_child = parse_decimal(att.get("entry_fee_child"), "entry_fee_child", allow_null=True)
            if fee_adult is None:
                raise ValueError(
                    f"Unknown adult entry fee for '{att['attraction_id']}' ({att.get('attraction_name', '')}). "
                    "Cannot assume zero."
                )
            if fee_adult < 0:
                raise ValueError(f"Negative adult entry fee for '{att['attraction_id']}': {fee_adult}.")
            if children_int > 0 and fee_child is None:
                raise ValueError(
                    f"Unknown child entry fee for '{att['attraction_id']}' ({att.get('attraction_name', '')}). "
                    "Cannot assume zero."
                )
            if fee_child is not None and fee_child < 0:
                raise ValueError(f"Negative child entry fee for '{att['attraction_id']}': {fee_child}.")
        except ValueError as exc:
            return _error_response(str(exc), currency=req_currency)

        adult_total = _quantize(fee_adult * Decimal(adults_int), rounding_precision)
        child_total = _quantize((fee_child or Decimal("0")) * Decimal(children_int), rounding_precision)
        att_total = _quantize(adult_total + child_total, rounding_precision)
        sightseeing_cost = _quantize(sightseeing_cost + att_total, rounding_precision)
        sightseeing_items.append(
            {
                "attraction_id": att["attraction_id"],
                "attraction_name": att.get("attraction_name", ""),
                "adult_count": adults_int,
                "entry_fee_adult": _format_money(fee_adult, rounding_precision),
                "child_count": children_int,
                "entry_fee_child": _format_money(fee_child, rounding_precision) if fee_child is not None else None,
                "total_cost": _format_money(att_total, rounding_precision),
            }
        )

    # 7. Subtotal, markup, GST, and final total
    additional_cost_q = _quantize(add_total, rounding_precision)
    subtotal = _quantize(hotel_cost + transport_cost + sightseeing_cost + additional_cost_q, rounding_precision)

    if markup_type_norm == "percentage":
        markup_amount = _quantize(subtotal * (markup_value / Decimal("100")), rounding_precision)
    else:
        markup_amount = _quantize(markup_value, rounding_precision)

    amount_before_gst = _quantize(subtotal + markup_amount, rounding_precision)
    taxable_base = amount_before_gst if gst_base_key == "subtotal_plus_markup" else subtotal
    gst_amount = _quantize(taxable_base * (gst_percentage / Decimal("100")), rounding_precision)
    total_price = _quantize(amount_before_gst + gst_amount, rounding_precision)

    breakdown = {
        "hotel_cost": _format_money(hotel_cost, rounding_precision),
        "transport_cost": _format_money(transport_cost, rounding_precision),
        "transport_details": {
            "rate_type": rate_type_raw,
            "base_cost": _format_money(transport_base_cost, rounding_precision),
            "driver_allowance_per_day": _format_money(driver_allowance, rounding_precision),
            "driver_allowance_total": _format_money(driver_allowance_total, rounding_precision),
            "included_km_total": included_km_total,
            "total_km": str(total_km_dec) if total_km_dec is not None else None,
            "extra_km": str(extra_km),
            "extra_km_charge": _format_money(extra_km_charge, rounding_precision),
        },
        "sightseeing_cost": _format_money(sightseeing_cost, rounding_precision),
        "sightseeing_items": sightseeing_items,
        "additional_cost": _format_money(additional_cost_q, rounding_precision),
        "additional_items": add_items,
        "subtotal": _format_money(subtotal, rounding_precision),
        "markup_type": markup_type_raw,
        "markup_value": str(markup_value),
        "markup_amount": _format_money(markup_amount, rounding_precision),
        "amount_before_gst": _format_money(amount_before_gst, rounding_precision),
        "gst_percentage": str(gst_percentage),
        "gst_base": gst_base_raw,
        "gst_amount": _format_money(gst_amount, rounding_precision),
        "total_price": _format_money(total_price, rounding_precision),
        "currency": req_currency,
        "rounding_precision": rounding_precision,
    }

    return {
        "status": "ok",
        "currency": req_currency,
        "hotel_rate_id": hotel["hotel_rate_id"],
        "hotel_name": hotel.get("hotel_name", ""),
        "hotel_rate_source": hotel.get("rate_source", ""),
        "transport_rate_id": transport["transport_rate_id"],
        "vehicle_type": transport.get("vehicle_type", ""),
        "transport_rate_source": transport.get("rate_source", ""),
        "rule_id": rule["rule_id"],
        "attraction_ids": [item["attraction_id"] for item in sightseeing_items],
        "rooms": rooms_int,
        "nights": nights_int,
        "transport_days": days_int,
        "adults": adults_int,
        "children": children_int,
        "pricing_breakdown": breakdown,
        "hotel_cost": breakdown["hotel_cost"],
        "transport_cost": breakdown["transport_cost"],
        "sightseeing_cost": breakdown["sightseeing_cost"],
        "additional_cost": breakdown["additional_cost"],
        "subtotal": breakdown["subtotal"],
        "markup_amount": breakdown["markup_amount"],
        "gst_amount": breakdown["gst_amount"],
        "total_price": breakdown["total_price"],
        "error": None,
        "message": (
            f"Calculated package price successfully: {req_currency} {breakdown['total_price']} "
            f"(rule {rule['rule_id']}, {gst_percentage}% GST on {gst_base_raw})."
        ),
    }


@tool
def calc_package_price(
    hotel_rate_id: str,
    transport_rate_id: str,
    rule_id: str,
    rooms: int,
    nights: int,
    transport_days: int,
    adults: int,
    children: int = 0,
    attraction_ids: list[str] | None = None,
    additional_cost: float = 0.0,
    total_km: float | None = None,
    travel_date: str | None = None,
    currency: str = "INR",
) -> str:
    """Deterministically calculate travel package pricing using Decimal arithmetic.

    Looks up authoritative hotel, transport, sightseeing, and pricing rule
    records, applies configured markup and 5% GST, and returns JSON with exact
    fixed-precision decimal strings and preserved rate source metadata.
    """
    result = calc_package_price_data(
        hotel_rate_id=hotel_rate_id,
        transport_rate_id=transport_rate_id,
        rule_id=rule_id,
        rooms=rooms,
        nights=nights,
        transport_days=transport_days,
        adults=adults,
        children=children,
        attraction_ids=attraction_ids,
        additional_cost=additional_cost,
        total_km=total_km,
        travel_date=travel_date,
        currency=currency,
    )
    return json.dumps(result, ensure_ascii=False)
