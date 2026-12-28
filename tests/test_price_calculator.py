import csv
import json
from decimal import Decimal
from pathlib import Path

from app.tools.database_lookup import APPROVED_DATASETS
from app.tools.price_calculator import calc_package_price, calc_package_price_data


def _write_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _seed_pricing_fixtures(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "hotel_rates.csv",
        list(APPROVED_DATASETS["hotel_rates"]["required_columns"]),
        [
            {
                "hotel_rate_id": "HR001",
                "hotel_id": "HTL001",
                "hotel_name": "Green Valley Demo Hotel",
                "destination_id": "DST001",
                "hotel_category": "3-Star",
                "room_type": "Deluxe",
                "max_occupancy": "2",
                "rate_per_night": "2500",
                "meal_plan": "Breakfast",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
            {
                "hotel_rate_id": "HR_NEG",
                "hotel_id": "HTL002",
                "hotel_name": "Negative Rate Demo Hotel",
                "destination_id": "DST001",
                "hotel_category": "3-Star",
                "room_type": "Standard",
                "max_occupancy": "2",
                "rate_per_night": "-500",
                "meal_plan": "Breakfast",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
        ],
    )
    _write_csv(
        tmp_path / "transport_rates.csv",
        list(APPROVED_DATASETS["transport_rates"]["required_columns"]),
        [
            {
                "transport_rate_id": "TR002",
                "vehicle_id": "VEH002",
                "destination_id": "DST001",
                "vehicle_type": "SUV",
                "seating_capacity": "6",
                "rate_type": "Per Day",
                "rate_per_day": "3500",
                "rate_per_km": "NULL",
                "included_km_per_day": "100",
                "extra_km_rate": "15",
                "driver_allowance": "400",
                "ac_available": "True",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
            {
                "transport_rate_id": "TR_KM",
                "vehicle_id": "VEH003",
                "destination_id": "DST001",
                "vehicle_type": "Sedan",
                "seating_capacity": "4",
                "rate_type": "Per Kilometre",
                "rate_per_day": "NULL",
                "rate_per_km": "14",
                "included_km_per_day": "NULL",
                "extra_km_rate": "NULL",
                "driver_allowance": "300",
                "ac_available": "True",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
        ],
    )
    _write_csv(
        tmp_path / "sightseeing.csv",
        list(APPROVED_DATASETS["sightseeing"]["required_columns"]),
        [
            {
                "attraction_id": "ATT001",
                "destination_id": "DST001",
                "attraction_name": "Tea Museum",
                "attraction_type": "Cultural",
                "visit_duration_hours": "2",
                "entry_fee_adult": "150",
                "entry_fee_child": "75",
                "opening_time": "09:00",
                "closing_time": "17:00",
                "description": "Tea history museum",
                "is_active": "True",
            },
            {
                "attraction_id": "ATT002",
                "destination_id": "DST001",
                "attraction_name": "Mattupetty Dam",
                "attraction_type": "Nature",
                "visit_duration_hours": "2",
                "entry_fee_adult": "50",
                "entry_fee_child": "25",
                "opening_time": "08:00",
                "closing_time": "18:00",
                "description": "Scenic dam",
                "is_active": "True",
            },
        ],
    )
    _write_csv(
        tmp_path / "pricing_rules.csv",
        list(APPROVED_DATASETS["pricing_rules"]["required_columns"]),
        [
            {
                "rule_id": "PR001",
                "client_id": "CL001",
                "markup_type": "Percentage",
                "markup_value": "10",
                "gst_percentage": "5",
                "gst_base": "Subtotal + Markup",
                "currency": "INR",
                "rounding_precision": "2",
                "effective_from": "2027-01-01",
                "effective_to": "2027-12-31",
                "is_active": "True",
            },
            {
                "rule_id": "PR_FIXED",
                "client_id": "CL002",
                "markup_type": "Fixed",
                "markup_value": "2000",
                "gst_percentage": "5",
                "gst_base": "Subtotal + Markup",
                "currency": "INR",
                "rounding_precision": "2",
                "effective_from": "2027-01-01",
                "effective_to": "2027-12-31",
                "is_active": "True",
            },
            {
                "rule_id": "PR_BAD_GST_BASE",
                "client_id": "CL003",
                "markup_type": "Percentage",
                "markup_value": "10",
                "gst_percentage": "5",
                "gst_base": "",
                "currency": "INR",
                "rounding_precision": "2",
                "effective_from": "2027-01-01",
                "effective_to": "2027-12-31",
                "is_active": "True",
            },
            {
                "rule_id": "PR_WRONG_GST",
                "client_id": "CL004",
                "markup_type": "Percentage",
                "markup_value": "10",
                "gst_percentage": "18",
                "gst_base": "Subtotal + Markup",
                "currency": "INR",
                "rounding_precision": "2",
                "effective_from": "2027-01-01",
                "effective_to": "2027-12-31",
                "is_active": "True",
            },
        ],
    )


def test_full_package_price_matches_schema_example(tmp_path: Path):
    """Covers hotel, transport, sightseeing, markup, GST, and final total."""
    _seed_pricing_fixtures(tmp_path)
    result = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR001",
        rooms=2,
        nights=4,
        transport_days=5,
        adults=4,
        children=0,
        attraction_ids=["ATT001", "ATT002"],
        travel_date="2027-01-10",
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    assert result["hotel_cost"] == "20000.00"
    assert result["transport_cost"] == "19500.00"
    assert result["sightseeing_cost"] == "800.00"
    assert result["subtotal"] == "40300.00"
    assert result["markup_amount"] == "4030.00"
    assert result["gst_amount"] == "2216.50"
    assert result["total_price"] == "46546.50"
    assert result["hotel_rate_source"] == "Synthetic Catalog"
    assert result["transport_rate_source"] == "Synthetic Catalog"
    assert Decimal(result["total_price"]) == Decimal("46546.50")


def test_transport_extra_km_and_child_sightseeing(tmp_path: Path):
    _seed_pricing_fixtures(tmp_path)
    result = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR_FIXED",
        rooms=1,
        nights=2,
        transport_days=2,
        adults=2,
        children=2,
        attraction_ids=["ATT001"],
        additional_expenses=[{"description": "Toll & Parking", "amount": "500"}],
        total_km=250,  # 200 km included, 50 extra km * 15 = 750
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    # Hotel: 1 * 2 * 2500 = 5000
    assert result["hotel_cost"] == "5000.00"
    # Transport: (3500 + 400) * 2 + 50 * 15 = 7800 + 750 = 8550
    assert result["transport_cost"] == "8550.00"
    # Sightseeing: 2 * 150 + 2 * 75 = 450
    assert result["sightseeing_cost"] == "450.00"
    assert result["additional_cost"] == "500.00"
    assert result["subtotal"] == "14500.00"
    assert result["markup_amount"] == "2000.00"
    assert result["gst_amount"] == "825.00"
    assert result["total_price"] == "17325.00"


def test_per_km_transport_requires_distance(tmp_path: Path):
    _seed_pricing_fixtures(tmp_path)
    err = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR_KM",
        rule_id="PR001",
        rooms=1,
        nights=1,
        transport_days=2,
        adults=2,
        data_dir=tmp_path,
    )
    assert err["status"] == "error"
    assert "total_km" in err["error"]

    ok = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR_KM",
        rule_id="PR001",
        rooms=1,
        nights=1,
        transport_days=2,
        adults=2,
        total_km=300,
        data_dir=tmp_path,
    )
    assert ok["status"] == "ok"
    # 300 * 14 + 2 * 300 = 4200 + 600 = 4800
    assert ok["transport_cost"] == "4800.00"


def test_negative_hotel_rate_rejected(tmp_path: Path):
    _seed_pricing_fixtures(tmp_path)
    result = calc_package_price_data(
        hotel_rate_id="HR_NEG",
        transport_rate_id="TR002",
        rule_id="PR001",
        rooms=1,
        nights=1,
        transport_days=1,
        adults=2,
        data_dir=tmp_path,
    )
    assert result["status"] == "error"
    assert "rate_per_night" in result["error"]


def test_missing_or_invalid_pricing_rule_rejected(tmp_path: Path):
    _seed_pricing_fixtures(tmp_path)
    missing = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR_MISSING",
        rooms=1,
        nights=1,
        transport_days=1,
        adults=2,
        data_dir=tmp_path,
    )
    assert missing["status"] == "error"
    assert "missing" in missing["error"].lower()

    bad_base = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR_BAD_GST_BASE",
        rooms=1,
        nights=1,
        transport_days=1,
        adults=2,
        data_dir=tmp_path,
    )
    assert bad_base["status"] == "error"
    assert "gst_base" in bad_base["error"]

    wrong_gst = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR_WRONG_GST",
        rooms=1,
        nights=1,
        transport_days=1,
        adults=2,
        data_dir=tmp_path,
    )
    assert wrong_gst["status"] == "error"
    assert "5%" in wrong_gst["error"]


def test_unsupported_currency_and_negative_inputs_rejected(tmp_path: Path):
    _seed_pricing_fixtures(tmp_path)
    bad_curr = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR001",
        rooms=1,
        nights=1,
        transport_days=1,
        adults=2,
        currency="USD",
        data_dir=tmp_path,
    )
    assert bad_curr["status"] == "error"
    assert "unsupported currency" in bad_curr["error"].lower()

    neg_add = calc_package_price_data(
        hotel_rate_id="HR001",
        transport_rate_id="TR002",
        rule_id="PR001",
        rooms=1,
        nights=1,
        transport_days=1,
        adults=2,
        additional_cost=-100,
        data_dir=tmp_path,
    )
    assert neg_add["status"] == "error"


def test_langchain_tool_returns_valid_json():
    raw = calc_package_price.invoke(
        {
            "hotel_rate_id": "HR001",
            "transport_rate_id": "TR002",
            "rule_id": "PR001",
            "rooms": 2,
            "nights": 4,
            "transport_days": 5,
            "adults": 4,
        }
    )
    parsed = json.loads(raw)
    assert "status" in parsed
