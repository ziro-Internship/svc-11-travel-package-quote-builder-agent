"""Day 8 demonstration: structured extraction, safe tool calling, and approval guards.

Run offline (default, deterministic synthetic fixtures):
    python scripts/demo_tool_calling.py

Note: This script NEVER calls real WhatsApp, payment, or external calendar APIs.
"""
from __future__ import annotations

import csv
import importlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm import OfflineLLM
from app.prompts import load_trip_extraction_prompt
from app.schemas import ClarificationResponse, TripRequest
from app.tool_executor import execute_tool_calls, extract_structured_output

db_mod = importlib.import_module("app.tools.database_lookup")


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _seed_synthetic_data(data_dir: Path) -> None:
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
                "description": "Tea plantations and mountain scenery",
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
                "description": "Synthetic tea museum attraction",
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
                "description": "Synthetic scenic dam attraction",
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


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    print("SVC-11 Day 8 Demo (MODE: OFFLINE SIMULATED TOOL CALLS + REAL TOOL EXECUTION)")
    print("Note: All catalog data used below is synthetic and written to a temp directory.")

    llm = OfflineLLM()
    extraction_prompt = load_trip_extraction_prompt()

    # 1. Structured extraction
    _print_section("1. Customer Request Extraction -> TripRequest (Offline)")
    user_query = (
        "We are 4 adults planning a trip to Munnar from 2027-01-10 to 2027-01-14. "
        "We want a 3-star hotel and an SUV within a budget of ₹60,000."
    )
    trip = extract_structured_output(
        llm,
        TripRequest,
        [SystemMessage(content=extraction_prompt), HumanMessage(content=user_query)],
    )
    print(json.dumps(trip.model_dump(mode="json"), indent=2))

    # 2–5. Simulated model-requested safe tool calls executed against real Day 6/7 tools
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        _seed_synthetic_data(tmp_dir)

        simulated_calls = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_hotel_001",
                    "name": "search_hotel_rates",
                    "args": {
                        "destination": "Munnar",
                        "check_in": "2027-01-10",
                        "check_out": "2027-01-14",
                        "adults": 4,
                        "children": 0,
                        "hotel_category": "3-Star",
                    },
                },
                {
                    "id": "call_transport_001",
                    "name": "search_transport_rates",
                    "args": {
                        "destination": "Munnar",
                        "travellers": 4,
                        "start_date": "2027-01-10",
                        "end_date": "2027-01-14",
                        "vehicle_type": "SUV",
                        "ac_required": True,
                    },
                },
                {
                    "id": "call_sightseeing_001",
                    "name": "get_sightseeing_info",
                    "args": {"destination": "Munnar"},
                },
                {
                    "id": "call_price_001",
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
                },
            ],
        )

        with patch.object(db_mod, "DEFAULT_DATA_DIR", tmp_dir):
            tool_messages = execute_tool_calls(simulated_calls)

        labels = [
            "2. Hotel Search Tool Call (Simulated Call -> Real Tool)",
            "3. Transport Search Tool Call (Simulated Call -> Real Tool)",
            "4. Sightseeing Search Tool Call (Simulated Call -> Real Tool)",
            "5. Package Price Calculation Tool Call (Simulated Call -> Real Tool)",
        ]
        for label, call, msg in zip(labels, simulated_calls.tool_calls, tool_messages):
            _print_section(label)
            print("Requested:", json.dumps(call))
            print(f"ToolMessage(tool_call_id={msg.tool_call_id}):")
            print(json.dumps(json.loads(msg.content), indent=2))

    # 6. Missing information clarification
    _print_section("6. Missing Information Clarification (Offline)")
    incomplete_query = "We want to plan a trip to Munnar next month."
    incomplete_trip = extract_structured_output(
        llm,
        TripRequest,
        [SystemMessage(content=extraction_prompt), HumanMessage(content=incomplete_query)],
    )
    clarification = ClarificationResponse(
        missing_fields=incomplete_trip.missing_fields,
        questions=[
            "What are your exact travel start and end dates (YYYY-MM-DD)?",
            "How many adults (and children, if any) will be travelling?",
        ],
        message="Please share your travel dates and traveller count so I can search accurate rates.",
        known_details={"destination": incomplete_trip.destination},
    )
    print(json.dumps(clarification.model_dump(mode="json"), indent=2))

    # 7. Unauthorized external action rejection
    _print_section("7. Unauthorized External Action Rejection")
    risky_calls = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_msg_001", "name": "send_message", "args": {"to": "CUST001", "text": "Quote"}},
            {"id": "call_pay_001", "name": "create_payment_link", "args": {"quote_id": "QTE001", "quote_version": 1}},
            {
                "id": "call_cal_001",
                "name": "create_calendar_event",
                "args": {"title": "Munnar Trip", "start_date": "2027-01-10", "end_date": "2027-01-14", "target": "external"},
            },
        ],
    )
    blocked_messages = execute_tool_calls(risky_calls)
    for msg in blocked_messages:
        print(f"ToolMessage(name={msg.name}, tool_call_id={msg.tool_call_id}): {msg.content}")


if __name__ == "__main__":
    main()
