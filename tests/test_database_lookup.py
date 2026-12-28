import csv
import json
from pathlib import Path

from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.database_lookup import (
    APPROVED_DATASETS,
    database_lookup,
    lookup_by_id,
    lookup_destination,
)


def _write_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _make_destinations(tmp_path: Path) -> None:
    headers = list(APPROVED_DATASETS["destinations"]["required_columns"])
    rows = [
        {
            "destination_id": "DST001",
            "destination_name": "Munnar",
            "state": "Kerala",
            "country": "India",
            "destination_type": "Hill Station",
            "recommended_days": "3",
            "best_season": "Sep-Mar",
            "description": "Tea plantations and mountain scenery",
            "is_active": "True",
        },
        {
            "destination_id": "DST002",
            "destination_name": "Goa",
            "state": "Goa",
            "country": "India",
            "destination_type": "Beach",
            "recommended_days": "4",
            "best_season": "Nov-Feb",
            "description": "Beaches and coastal attractions",
            "is_active": "True",
        },
    ]
    _write_csv(tmp_path / "destinations.csv", headers, rows)


def test_existing_record_found(tmp_path: Path):
    _make_destinations(tmp_path)
    result = lookup_by_id("destinations", "DST001", data_dir=tmp_path)
    assert result["status"] == "ok"
    assert result["record_id"] == "DST001"
    assert result["record"]["destination_name"] == "Munnar"
    assert result["error"] is None
    assert json.dumps(result)


def test_unknown_record_id(tmp_path: Path):
    _make_destinations(tmp_path)
    result = lookup_by_id("destinations", "DST999", data_dir=tmp_path)
    assert result["status"] == "not_found"
    assert result["record"] is None
    assert result["error"] is None
    assert "DST999" in result["message"]


def test_missing_dataset_file(tmp_path: Path):
    result = lookup_by_id("hotel_rates", "HR001", data_dir=tmp_path)
    assert result["status"] == "error"
    assert result["record"] is None
    assert "not found" in result["error"].lower()


def test_invalid_dataset_name(tmp_path: Path):
    result = lookup_by_id("secret_passwords", "1", data_dir=tmp_path)
    assert result["status"] == "error"
    assert result["record"] is None
    assert "unapproved" in result["error"].lower()


def test_path_traversal_attempt(tmp_path: Path):
    for bad_name in ("../config/client", "..\\secrets", "destinations/../../etc/passwd", "foo..bar"):
        result = lookup_by_id(bad_name, "1", data_dir=tmp_path)
        assert result["status"] == "error"
        assert result["record"] is None
        assert "invalid dataset name" in result["error"].lower()


def test_malformed_dataset_missing_columns(tmp_path: Path):
    _write_csv(
        tmp_path / "destinations.csv",
        ["destination_id", "destination_name"],
        [{"destination_id": "DST001", "destination_name": "Munnar"}],
    )
    result = lookup_by_id("destinations", "DST001", data_dir=tmp_path)
    assert result["status"] == "error"
    assert "missing required column" in result["error"].lower()


def test_trip_request_strips_sensitive_customer_fields(tmp_path: Path):
    headers = list(APPROVED_DATASETS["trip_requests"]["required_columns"])
    _write_csv(
        tmp_path / "trip_requests.csv",
        headers,
        [
            {
                "request_id": "REQ001",
                "customer_id": "CUST001",
                "customer_name": "Sensitive Fictional Name",
                "raw_request": "Private customer message text",
                "destination_id": "DST001",
                "start_date": "2027-01-10",
                "end_date": "2027-01-14",
                "duration_days": "5",
                "nights": "4",
                "adults": "4",
                "children": "0",
                "budget": "60000",
                "hotel_category": "3-Star",
                "transport_preference": "SUV",
                "special_requirements": "Breakfast included",
                "request_status": "Pending",
                "created_at": "2026-12-01T10:00:00",
            }
        ],
    )
    result = lookup_by_id("trip_requests", "REQ001", data_dir=tmp_path)
    assert result["status"] == "ok"
    assert "customer_name" not in result["record"]
    assert "raw_request" not in result["record"]
    assert result["record"]["destination_id"] == "DST001"


def test_destination_lookup_by_name_and_id(tmp_path: Path):
    _make_destinations(tmp_path)
    by_name = lookup_destination("munnar", data_dir=tmp_path)
    assert by_name["status"] == "ok"
    assert by_name["count"] == 1
    assert by_name["results"][0]["destination_id"] == "DST001"

    by_id = lookup_destination("DST002", data_dir=tmp_path)
    assert by_id["status"] == "ok"
    assert by_id["results"][0]["destination_name"] == "Goa"


def test_tool_registration_preserves_starter_tools():
    tool_names = {t.name for t in TOOLS}
    assert {"lookup_record", "send_message", "database_lookup"}.issubset(tool_names)
    assert "send_message" in NEEDS_APPROVAL
    assert "database_lookup" not in NEEDS_APPROVAL
    # Invoking the LangChain tool returns valid JSON even when CSVs are absent
    raw = database_lookup.invoke({"dataset_name": "invalid_ds", "record_id": "X1"})
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
