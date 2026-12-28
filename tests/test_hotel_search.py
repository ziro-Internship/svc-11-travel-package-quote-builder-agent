import csv
import json
from pathlib import Path

from app.tools.database_lookup import APPROVED_DATASETS
from app.tools.hotel_search import search_hotel_rates, search_hotel_rates_data


def _write_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _seed_hotel_fixtures(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "destinations.csv",
        list(APPROVED_DATASETS["destinations"]["required_columns"]),
        [
            {
                "destination_id": "DST001",
                "destination_name": "Munnar",
                "state": "Kerala",
                "country": "India",
                "destination_type": "Hill Station",
                "recommended_days": "3",
                "best_season": "Sep-Mar",
                "description": "Tea plantations",
                "is_active": "True",
            }
        ],
    )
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
                "hotel_rate_id": "HR002",
                "hotel_id": "HTL002",
                "hotel_name": "Mountain View Demo Resort",
                "destination_id": "DST001",
                "hotel_category": "4-Star",
                "room_type": "Suite",
                "max_occupancy": "3",
                "rate_per_night": "4500",
                "meal_plan": "Breakfast",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
            {
                "hotel_rate_id": "HR_EXPIRED",
                "hotel_id": "HTL003",
                "hotel_name": "Old Rate Demo Inn",
                "destination_id": "DST001",
                "hotel_category": "3-Star",
                "room_type": "Standard",
                "max_occupancy": "2",
                "rate_per_night": "1800",
                "meal_plan": "Room Only",
                "valid_from": "2026-01-01",
                "valid_to": "2026-12-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
            {
                "hotel_rate_id": "HR_INACTIVE",
                "hotel_id": "HTL004",
                "hotel_name": "Closed Demo Lodge",
                "destination_id": "DST001",
                "hotel_category": "3-Star",
                "room_type": "Deluxe",
                "max_occupancy": "2",
                "rate_per_night": "2000",
                "meal_plan": "Breakfast",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "False",
            },
            {
                "hotel_rate_id": "HR_USD",
                "hotel_id": "HTL005",
                "hotel_name": "Dollar Demo Hotel",
                "destination_id": "DST001",
                "hotel_category": "3-Star",
                "room_type": "Deluxe",
                "max_occupancy": "2",
                "rate_per_night": "100",
                "meal_plan": "Breakfast",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "USD",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
        ],
    )


def test_valid_hotel_search(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="Munnar",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=4,
        hotel_category="3-Star",
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    assert result["nights"] == 4
    assert result["count"] == 1
    hit = result["results"][0]
    assert hit["hotel_rate_id"] == "HR001"
    assert hit["rate_source"] == "Synthetic Catalog"
    assert hit["required_rooms"] == 2
    assert "do not guarantee" in result["availability_notice"].lower()
    assert json.dumps(result)


def test_unknown_destination(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="Atlantis",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=2,
        data_dir=tmp_path,
    )
    assert result["status"] == "empty"
    assert result["count"] == 0
    assert result["results"] == []
    assert "not found" in result["message"].lower()


def test_invalid_hotel_category_returns_empty(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=2,
        hotel_category="7-Star",
        data_dir=tmp_path,
    )
    assert result["status"] == "empty"
    assert result["count"] == 0
    assert "7-Star" in result["message"]


def test_expired_hotel_rate_excluded(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=2,
        data_dir=tmp_path,
    )
    ids = {r["hotel_rate_id"] for r in result["results"]}
    assert "HR_EXPIRED" not in ids
    assert "HR001" in ids


def test_inactive_hotel_rate_excluded(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=2,
        data_dir=tmp_path,
    )
    ids = {r["hotel_rate_id"] for r in result["results"]}
    assert "HR_INACTIVE" not in ids
    assert "HR_USD" not in ids


def test_correct_room_count_calculation(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-12",
        adults=4,
        children=1,
        data_dir=tmp_path,
    )
    by_id = {r["hotel_rate_id"]: r for r in result["results"]}
    # 5 travellers: max_occ=2 -> 3 rooms; max_occ=3 -> 2 rooms
    assert by_id["HR001"]["required_rooms"] == 3
    assert by_id["HR002"]["required_rooms"] == 2


def test_invalid_travel_dates(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-14",
        check_out="2027-01-10",
        adults=2,
        data_dir=tmp_path,
    )
    assert result["status"] == "error"
    assert "after check_in" in result["error"].lower()

    bad_format = search_hotel_rates_data(
        destination="DST001",
        check_in="10-01-2027",
        check_out="2027-01-14",
        adults=2,
        data_dir=tmp_path,
    )
    assert bad_format["status"] == "error"
    assert "yyyy-mm-dd" in bad_format["error"].lower()


def test_invalid_traveller_count(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    res_zero = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=0,
        data_dir=tmp_path,
    )
    assert res_zero["status"] == "error"
    assert "adults" in res_zero["error"].lower()

    res_neg = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-14",
        adults=2,
        children=-1,
        data_dir=tmp_path,
    )
    assert res_neg["status"] == "error"
    assert "children" in res_neg["error"].lower()


def test_price_range_filter(tmp_path: Path):
    _seed_hotel_fixtures(tmp_path)
    result = search_hotel_rates_data(
        destination="DST001",
        check_in="2027-01-10",
        check_out="2027-01-12",
        adults=2,
        min_price=3000,
        max_price=5000,
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    assert [r["hotel_rate_id"] for r in result["results"]] == ["HR002"]


def test_hotel_search_tool_json_serializable():
    raw = search_hotel_rates.invoke(
        {
            "destination": "Munnar",
            "check_in": "2027-01-14",
            "check_out": "2027-01-10",
            "adults": 2,
        }
    )
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
