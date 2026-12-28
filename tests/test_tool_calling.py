import csv
import importlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from app.tool_executor import SAFE_TOOLS, bind_safe_tools, execute_tool_calls

db_mod = importlib.import_module("app.tools.database_lookup")


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _seed_data(data_dir: Path) -> None:
    _write_csv(
        data_dir / "destinations.csv",
        list(db_mod.APPROVED_DATASETS["destinations"]["required_columns"]),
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
        data_dir / "hotel_rates.csv",
        list(db_mod.APPROVED_DATASETS["hotel_rates"]["required_columns"]),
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
            }
        ],
    )
    _write_csv(
        data_dir / "transport_rates.csv",
        list(db_mod.APPROVED_DATASETS["transport_rates"]["required_columns"]),
        [
            {
                "transport_rate_id": "TR002",
                "vehicle_id": "VEH002",
                "destination_id": "DST001",
                "vehicle_type": "SUV",
                "seating_capacity": "6",
                "rate_type": "Per Day",
                "rate_per_day": "3500",
                "rate_per_km": "",
                "included_km_per_day": "100",
                "extra_km_rate": "15",
                "driver_allowance": "400",
                "ac_available": "True",
                "valid_from": "2027-01-01",
                "valid_to": "2027-03-31",
                "currency": "INR",
                "rate_source": "Synthetic Catalog",
                "is_active": "True",
            }
        ],
    )
    _write_csv(
        data_dir / "sightseeing.csv",
        list(db_mod.APPROVED_DATASETS["sightseeing"]["required_columns"]),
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
                "description": "Tea museum demo",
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
                "opening_time": "09:30",
                "closing_time": "17:00",
                "description": "Dam demo",
                "is_active": "True",
            },
        ],
    )
    _write_csv(
        data_dir / "pricing_rules.csv",
        list(db_mod.APPROVED_DATASETS["pricing_rules"]["required_columns"]),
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
            }
        ],
    )


def test_bind_safe_tools_binds_only_safe_tools():
    mock_llm = MagicMock()
    bind_safe_tools(mock_llm)
    mock_llm.bind_tools.assert_called_once()
    bound_names = {t.name for t in mock_llm.bind_tools.call_args.args[0]}
    assert bound_names == {
        "database_lookup",
        "search_hotel_rates",
        "search_transport_rates",
        "get_sightseeing_info",
        "calc_package_price",
        "generate_quote_pdf",
    }
    assert len(SAFE_TOOLS) == 6


def test_hotel_tool_call_executed_correctly(tmp_path):
    _seed_data(tmp_path)
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_hotel_1",
                "name": "search_hotel_rates",
                "args": {
                    "destination": "Munnar",
                    "check_in": "2027-01-10",
                    "check_out": "2027-01-14",
                    "adults": 4,
                    "hotel_category": "3-Star",
                },
            }
        ],
    )
    with patch.object(db_mod, "DEFAULT_DATA_DIR", tmp_path):
        msgs = execute_tool_calls(ai)
    assert len(msgs) == 1
    assert isinstance(msgs[0], ToolMessage)
    assert msgs[0].tool_call_id == "call_hotel_1"
    payload = json.loads(msgs[0].content)
    assert payload["status"] == "ok"
    assert payload["results"][0]["hotel_rate_id"] == "HR001"


def test_transport_tool_call_executed_correctly(tmp_path):
    _seed_data(tmp_path)
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_transport_1",
                "name": "search_transport_rates",
                "args": {
                    "destination": "Munnar",
                    "travellers": 4,
                    "start_date": "2027-01-10",
                    "end_date": "2027-01-14",
                    "vehicle_type": "SUV",
                },
            }
        ],
    )
    with patch.object(db_mod, "DEFAULT_DATA_DIR", tmp_path):
        msgs = execute_tool_calls(ai)
    payload = json.loads(msgs[0].content)
    assert msgs[0].tool_call_id == "call_transport_1"
    assert payload["status"] == "ok"
    assert payload["results"][0]["transport_rate_id"] == "TR002"


def test_sightseeing_tool_call_executed_correctly(tmp_path):
    _seed_data(tmp_path)
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_sightseeing_1",
                "name": "get_sightseeing_info",
                "args": {"destination": "Munnar"},
            }
        ],
    )
    with patch.object(db_mod, "DEFAULT_DATA_DIR", tmp_path):
        msgs = execute_tool_calls(ai)
    payload = json.loads(msgs[0].content)
    assert msgs[0].tool_call_id == "call_sightseeing_1"
    assert payload["status"] == "ok"
    assert payload["count"] == 2


def test_price_calculator_tool_call_executed_correctly(tmp_path):
    _seed_data(tmp_path)
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_price_1",
                "name": "calc_package_price",
                "args": {
                    "hotel_rate_id": "HR001",
                    "transport_rate_id": "TR002",
                    "rule_id": "PR001",
                    "rooms": 2,
                    "nights": 4,
                    "transport_days": 5,
                    "adults": 4,
                    "children": 0,
                    "attraction_ids": ["ATT001", "ATT002"],
                    "travel_date": "2027-01-10",
                },
            }
        ],
    )
    with patch.object(db_mod, "DEFAULT_DATA_DIR", tmp_path):
        msgs = execute_tool_calls(ai)
    payload = json.loads(msgs[0].content)
    assert msgs[0].tool_call_id == "call_price_1"
    assert payload["status"] == "ok"
    assert payload["total_price"] == "46546.50"


def test_unknown_tool_is_rejected():
    ai = AIMessage(
        content="",
        tool_calls=[{"id": "call_bad_1", "name": "delete_database", "args": {}}],
    )
    msgs = execute_tool_calls(ai)
    payload = json.loads(msgs[0].content)
    assert msgs[0].tool_call_id == "call_bad_1"
    assert payload["status"] == "rejected"


def test_invalid_tool_arguments_are_rejected():
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_invalid_1",
                "name": "search_hotel_rates",
                "args": {"destination": "Munnar"},  # missing required check_in, check_out, adults
            }
        ],
    )
    msgs = execute_tool_calls(ai)
    payload = json.loads(msgs[0].content)
    assert msgs[0].tool_call_id == "call_invalid_1"
    assert payload["status"] == "invalid_args"


def test_tool_execution_failure_is_handled():
    @tool
    def failing_tool(query: str) -> str:
        """Always raises for error-handling verification."""
        raise RuntimeError(f"boom: {query}")

    ai = AIMessage(
        content="",
        tool_calls=[{"id": "call_fail_1", "name": "failing_tool", "args": {"query": "test"}}],
    )
    msgs = execute_tool_calls(ai, tools_map={"failing_tool": failing_tool})
    payload = json.loads(msgs[0].content)
    assert msgs[0].tool_call_id == "call_fail_1"
    assert payload["status"] == "error"
    assert "boom" in payload["error"]


def test_unauthorized_external_actions_are_blocked():
    ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_msg", "name": "send_message", "args": {"to": "CUST001", "text": "Hi"}},
            {"id": "call_pay", "name": "create_payment_link", "args": {"quote_id": "QTE001", "quote_version": 1}},
            {
                "id": "call_cal",
                "name": "create_calendar_event",
                "args": {"title": "Trip", "start_date": "2027-01-10", "end_date": "2027-01-14", "target": "external"},
            },
        ],
    )
    msgs = execute_tool_calls(ai)
    assert len(msgs) == 3
    for expected_id, msg in zip(["call_msg", "call_pay", "call_cal"], msgs):
        payload = json.loads(msg.content)
        assert msg.tool_call_id == expected_id
        assert payload["status"] == "blocked"


def test_repeated_tool_calls_are_limited(tmp_path):
    _seed_data(tmp_path)
    repeated_args = {"destination": "Munnar"}
    ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_r1", "name": "get_sightseeing_info", "args": repeated_args},
            {"id": "call_r2", "name": "get_sightseeing_info", "args": repeated_args},
            {"id": "call_r3", "name": "get_sightseeing_info", "args": repeated_args},
        ],
    )
    with patch.object(db_mod, "DEFAULT_DATA_DIR", tmp_path):
        msgs = execute_tool_calls(ai, max_repeats=2)
    assert json.loads(msgs[0].content)["status"] == "ok"
    assert json.loads(msgs[1].content)["status"] == "ok"
    third = json.loads(msgs[2].content)
    assert msgs[2].tool_call_id == "call_r3"
    assert third["status"] == "limit_exceeded"
