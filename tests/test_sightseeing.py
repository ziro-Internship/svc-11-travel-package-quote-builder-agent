import csv
import json
from pathlib import Path

from app.tools.database_lookup import APPROVED_DATASETS
from app.tools.sightseeing import get_sightseeing_info, get_sightseeing_info_data


def _write_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _seed_sightseeing_fixtures(tmp_path: Path) -> None:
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
                "description": "Synthetic tea heritage museum entry",
                "is_active": "True",
            },
            {
                "attraction_id": "ATT002",
                "destination_id": "DST001",
                "attraction_name": "Mattupetty Dam",
                "attraction_type": "Nature",
                "visit_duration_hours": "2.5",
                "entry_fee_adult": "50",
                "entry_fee_child": "25",
                "opening_time": "09:30",
                "closing_time": "16:30",
                "description": "Scenic dam and reservoir",
                "is_active": "True",
            },
            {
                "attraction_id": "ATT_INACTIVE",
                "destination_id": "DST001",
                "attraction_name": "Closed Viewpoint",
                "attraction_type": "Nature",
                "visit_duration_hours": "1",
                "entry_fee_adult": "0",
                "entry_fee_child": "0",
                "opening_time": "08:00",
                "closing_time": "18:00",
                "description": "Temporarily closed attraction",
                "is_active": "False",
            },
        ],
    )


def test_valid_destination_attractions(tmp_path: Path):
    _seed_sightseeing_fixtures(tmp_path)
    result = get_sightseeing_info_data(destination="Munnar", data_dir=tmp_path)
    assert result["status"] == "ok"
    assert result["count"] == 2
    assert result["is_synthetic"] is True
    assert "synthetic" in result["data_notice"].lower()

    first = result["results"][0]
    assert first["attraction_id"] == "ATT001"
    assert first["attraction_name"] == "Tea Museum"
    assert first["attraction_type"] == "Cultural"
    assert first["visit_duration_hours"] == 2.0
    assert first["entry_fee_adult"] == 150.0
    assert first["entry_fee_child"] == 75.0
    assert first["opening_time"] == "09:00"
    assert first["closing_time"] == "17:00"
    assert "description" in first
    assert json.dumps(result)


def test_unknown_destination(tmp_path: Path):
    _seed_sightseeing_fixtures(tmp_path)
    result = get_sightseeing_info_data(destination="UnknownCity", data_dir=tmp_path)
    assert result["status"] == "empty"
    assert result["count"] == 0
    assert result["results"] == []
    assert "not found" in result["message"].lower()


def test_attraction_category_filtering(tmp_path: Path):
    _seed_sightseeing_fixtures(tmp_path)
    result = get_sightseeing_info_data(
        destination="DST001",
        attraction_type="Nature",
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    assert result["count"] == 1
    assert result["results"][0]["attraction_id"] == "ATT002"


def test_inactive_attractions_excluded(tmp_path: Path):
    _seed_sightseeing_fixtures(tmp_path)
    result = get_sightseeing_info_data(destination="DST001", data_dir=tmp_path)
    ids = {r["attraction_id"] for r in result["results"]}
    assert "ATT_INACTIVE" not in ids


def test_optional_duration_and_fee_filters(tmp_path: Path):
    _seed_sightseeing_fixtures(tmp_path)
    result = get_sightseeing_info_data(
        destination="DST001",
        max_duration_hours=2,
        max_entry_fee_adult=200,
        data_dir=tmp_path,
    )
    assert result["status"] == "ok"
    assert [r["attraction_id"] for r in result["results"]] == ["ATT001"]


def test_missing_sightseeing_dataset_reports_error(tmp_path: Path):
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
    result = get_sightseeing_info_data(destination="Munnar", data_dir=tmp_path)
    assert result["status"] == "error"
    assert "not found" in result["error"].lower()


def test_sightseeing_tool_json_serializable():
    raw = get_sightseeing_info.invoke({"destination": "Munnar"})
    parsed = json.loads(raw)
    assert parsed["is_synthetic"] is True
    assert parsed["status"] in {"ok", "empty", "error"}
