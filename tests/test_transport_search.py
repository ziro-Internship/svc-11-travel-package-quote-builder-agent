import csv
import json
from pathlib import Path

from app.tools.database_lookup import APPROVED_DATASETS
from app.tools.transport_search import search_transport_rates, search_transport_rates_data


def _write_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _seed_transport_fixtures(tmp_path: Path) -> None:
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
        tmp_path / "transport_rates.csv",
        list(APPROVED_DATASETS["transport_rates"]["required_columns"]),
        [
            {
                "transport_rate_id": "TR001",
                "vehicle_id": "VEH001",
                "destination_id": "DST001",
                "vehicle_type": "Sedan",
                "seating_capacity": "4",
                "rate_type": "Per Day",
                "rate_per_day": "2500",
                "rate_per_km": "NULL",
                "included_km_per_day": "100",
                "extra_km_rate": "12",
                "driver_allowance": "300",
                "ac_available": "True",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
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
                "transport_rate_id": "TR_EXPIRED",
                "vehicle_id": "VEH003",
                "destination_id": "DST001",
                "vehicle_type": "SUV",
                "seating_capacity": "6",
                "rate_type": "Per Day",
                "rate_per_day": "3000",
                "rate_per_km": "NULL",
                "included_km_per_day": "100",
                "extra_km_rate": "14",
                "driver_allowance": "350",
                "ac_available": "True",
                "valid_from": "2026-01-01",
                "valid_to": "2026-12-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            },
            {
                "transport_rate_id": "TR_INACTIVE",
                "vehicle_id": "VEH004",
                "destination_id": "DST001",
                "vehicle_type": "Tempo Traveller",
                "seating_capacity": "12",
                "rate_type": "Per Day",
                "rate_per_day": "5500",
                "rate_per_km": "NULL",
                "included_km_per_day": "150",
                "extra_km_rate": "20",
                "driver_allowance": "500",
                "ac_available": "True",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "False",
            },
        ],
    )


def test_valid_vehicle_search(tmp_path: Path):
    _seed_transport_fixtures(tmp_path)
    result = search_transport_rates_data(
        destination="Munnar",
        travellers=4,
        start_date="2027-01-10",
        end_date="2027-01-14",
        vehicle_type="SUV",
        ac_required=True,
        duration_days=5,
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    assert result["duration_days"] == 5
    assert result["count"] == 1
    hit = result["results"][0]
    assert hit["transport_rate_id"] == "TR002"
    assert hit["rate_per_day"] == 3500.0
    assert hit["rate_per_km"] is None
    assert hit["included_km_per_day"] == 100
    assert hit["extra_km_rate"] == 15.0
    assert hit["driver_allowance"] == 400.0
    assert "total_price" not in hit
    assert json.dumps(result)


def test_insufficient_vehicle_capacity(tmp_path: Path):
    _seed_transport_fixtures(tmp_path)
    result = search_transport_rates_data(
        destination="DST001",
        travellers=5,
        start_date="2027-01-10",
        end_date="2027-01-12",
        data_dir=tmp_path,
    )
    ids = {r["transport_rate_id"] for r in result["results"]}
    assert "TR001" not in ids  # seating_capacity=4 < 5
    assert "TR002" in ids      # seating_capacity=6 >= 5


def test_expired_transport_rate_excluded(tmp_path: Path):
    _seed_transport_fixtures(tmp_path)
    result = search_transport_rates_data(
        destination="DST001",
        travellers=4,
        start_date="2027-01-10",
        end_date="2027-01-12",
        data_dir=tmp_path,
    )
    ids = {r["transport_rate_id"] for r in result["results"]}
    assert "TR_EXPIRED" not in ids


def test_inactive_transport_rate_excluded(tmp_path: Path):
    _seed_transport_fixtures(tmp_path)
    result = search_transport_rates_data(
        destination="DST001",
        travellers=4,
        start_date="2027-01-10",
        end_date="2027-01-12",
        data_dir=tmp_path,
    )
    ids = {r["transport_rate_id"] for r in result["results"]}
    assert "TR_INACTIVE" not in ids


def test_invalid_traveller_count(tmp_path: Path):
    _seed_transport_fixtures(tmp_path)
    result = search_transport_rates_data(
        destination="DST001",
        travellers=0,
        start_date="2027-01-10",
        end_date="2027-01-12",
        data_dir=tmp_path,
    )
    assert result["status"] == "error"
    assert "travellers" in result["error"].lower()


def test_duration_mismatch_rejected(tmp_path: Path):
    _seed_transport_fixtures(tmp_path)
    result = search_transport_rates_data(
        destination="DST001",
        travellers=2,
        start_date="2027-01-10",
        end_date="2027-01-14",
        duration_days=3,
        data_dir=tmp_path,
    )
    assert result["status"] == "error"
    assert "duration_days" in result["error"].lower()


def test_transport_tool_json_serializable():
    raw = search_transport_rates.invoke(
        {
            "destination": "Munnar",
            "travellers": 0,
            "start_date": "2027-01-10",
            "end_date": "2027-01-12",
        }
    )
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
