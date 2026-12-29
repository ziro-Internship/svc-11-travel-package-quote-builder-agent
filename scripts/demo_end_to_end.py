"""Day 9 end-to-end demonstration for SVC-11 Travel Package Quote Builder Agent.

Runs three complete workflows using the real Day 6/7 tools and Day 9 LangGraph
Plan-and-Execute graph with synthetic CSV datasets and mock messaging:

1. Complete Munnar request -> Plan & Execute -> Pricing -> PDF -> Human Approval
   Interrupt -> Approved Resume -> Simulated Delivery.
2. Incomplete request -> Clarification Interrupt -> Follow-up Resume -> Plan & Execute.
3. Complete request -> Human Approval Rejected -> Stop Safely (no external delivery).

Run offline (default, deterministic):
    python scripts/demo_end_to_end.py

Note: This script NEVER calls real WhatsApp, payment, or external calendar APIs.
"""
from __future__ import annotations

import csv
import importlib
import json
import sys
import tempfile
from pathlib import Path

from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.graph import build_travel_graph
from app.llm import OfflineLLM
from app.state import create_initial_state
from app.tools.messaging import ApprovalRegistry, DeliveryStore

db_mod = importlib.import_module("app.tools.database_lookup")


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def seed_synthetic_dataset(data_dir: Path) -> None:
    """Seed synthetic CSV datasets matching DATA_SCHEMA.md."""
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
            },
            {
                "hotel_rate_id": "HR002",
                "hotel_id": "HTL002",
                "hotel_name": "Mountain View Demo Resort",
                "destination_id": "DST001",
                "hotel_category": "4-Star",
                "room_type": "Deluxe",
                "max_occupancy": "2",
                "rate_per_night": "4200",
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
        data_dir / "transport_rates.csv",
        list(db_mod.APPROVED_DATASETS["transport_rates"]["required_columns"]),
        [
            {
                "transport_rate_id": "TR001",
                "vehicle_id": "VEH001",
                "destination_id": "DST001",
                "vehicle_type": "Sedan",
                "seating_capacity": "4",
                "rate_type": "Per Day",
                "rate_per_day": "2500",
                "rate_per_km": "",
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
            },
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


def _header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    print("SVC-11 Day 9 End-to-End Demo")
    print("LLM Execution Mode : OFFLINE (OfflineLLM - deterministic, no API key used)")
    print("Messaging Provider : MOCK (no real WhatsApp/payment/calendar calls)")

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove previous demo PDFs so repeated demo runs stay clean
    for old_pdf in output_dir.glob("DEMO-QTE-*_v*.pdf"):
        old_pdf.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        seed_synthetic_dataset(data_dir)

        approvals = ApprovalRegistry()
        deliveries = DeliveryStore()
        graph = build_travel_graph(
            llm=OfflineLLM(),
            data_dir=data_dir,
            output_dir=output_dir,
            approval_registry=approvals,
            delivery_store=deliveries,
        )

        # ------------------------------------------------------------------
        # WORKFLOW 1: Complete request -> Approve -> Simulated Delivery
        # ------------------------------------------------------------------
        _header("WORKFLOW 1: Complete Munnar Request (Approve & Deliver)")
        prompt_1 = (
            "Plan a 5-day, 4-night Munnar trip for 4 adults from January 10 to "
            "January 14, 2027, with a 3-star hotel, AC SUV and a budget of INR 60000."
        )
        cfg_1 = {"configurable": {"thread_id": "demo-thread-001"}}
        init_1 = create_initial_state(
            prompt_1,
            request_id="DEMO-REQ-001",
            quote_id="DEMO-QTE-001",
            recipient_id="SYNTHETIC_CUST_001",
        )
        paused_1 = graph.invoke(init_1, cfg_1)

        print("\nStructured Customer Requirements:")
        print(json.dumps(paused_1["trip_request"], indent=2))
        print("\nGenerated Execution Plan:")
        print(json.dumps(paused_1["plan"], indent=2))
        print("\nRetrieved Hotel Options:")
        print(json.dumps(paused_1["hotel_options"], indent=2))
        print("\nRetrieved Transport Options:")
        print(json.dumps(paused_1["transport_options"], indent=2))
        print("\nRetrieved Sightseeing Options:")
        print(json.dumps(paused_1["sightseeing_options"], indent=2))
        print("\nDay-wise Itinerary:")
        print(json.dumps(paused_1["itinerary"], indent=2))
        print("\nCalculated Package Price (Python Decimal Engine):")
        print(json.dumps(paused_1["pricing_breakdown"], indent=2))
        print("\nBudget Validation:", json.dumps(paused_1["budget_summary"], indent=2))
        print("\nGenerated PDF:", paused_1["pdf_path"])

        interrupt_1 = paused_1["__interrupt__"][0].value
        print("\nHuman Approval Interrupt Payload Summary:")
        print(
            json.dumps(
                {
                    "type": interrupt_1["type"],
                    "quote_id": interrupt_1["quote_id"],
                    "quote_version": interrupt_1["quote_version"],
                    "recipient_id": interrupt_1["recipient_id"],
                    "requested_action": interrupt_1["requested_action"],
                    "pdf_path": interrupt_1["pdf_path"],
                    "allowed_decisions": interrupt_1["allowed_decisions"],
                },
                indent=2,
            )
        )

        # Resume with trusted approval
        final_1 = graph.invoke(
            Command(resume={"decision": "approve", "approved_by": "demo_travel_agent"}),
            cfg_1,
        )
        print("\nSimulated Quotation Delivery Result:")
        print(json.dumps(final_1["delivery_result"], indent=2))
        print("\nFinal Workflow Status:", final_1["workflow_status"])
        print("Final Response:", final_1["final_response"])

        # ------------------------------------------------------------------
        # WORKFLOW 2: Missing information -> Clarification -> Resume
        # ------------------------------------------------------------------
        _header("WORKFLOW 2: Missing Information -> Clarification -> Resume")
        cfg_2 = {"configurable": {"thread_id": "demo-thread-002"}}
        init_2 = create_initial_state(
            "Plan a Munnar trip for my family with a 3-star hotel.",
            request_id="DEMO-REQ-002",
            quote_id="DEMO-QTE-002",
            recipient_id="SYNTHETIC_CUST_002",
        )
        paused_2 = graph.invoke(init_2, cfg_2)
        clar_interrupt = paused_2["__interrupt__"][0].value
        print("\nClarification Interrupt Triggered:")
        print(json.dumps(clar_interrupt, indent=2))

        resumed_2 = graph.invoke(
            Command(resume="2027-01-10 to 2027-01-14 for 4 adults with SUV budget INR 60000"),
            cfg_2,
        )
        print("\nAfter Follow-up -> Paused at Human Approval:")
        print("Trip Request:", json.dumps(resumed_2["trip_request"], indent=2))
        print("Total Price:", resumed_2["pricing_breakdown"]["total_price"], resumed_2["pricing_breakdown"]["currency"])
        print("PDF Path:", resumed_2["pdf_path"])
        print("Workflow Status:", resumed_2["workflow_status"])

        # ------------------------------------------------------------------
        # WORKFLOW 3: Human Approval Rejected -> Stop Safely
        # ------------------------------------------------------------------
        _header("WORKFLOW 3: Human Approval Rejected (No External Delivery)")
        cfg_3 = {"configurable": {"thread_id": "demo-thread-003"}}
        init_3 = create_initial_state(
            prompt_1,
            request_id="DEMO-REQ-003",
            quote_id="DEMO-QTE-003",
            recipient_id="SYNTHETIC_CUST_003",
        )
        paused_3 = graph.invoke(init_3, cfg_3)
        print("Paused at approval for:", paused_3["quote_id"], "v" + str(paused_3["quote_version"]))
        final_3 = graph.invoke(
            Command(
                resume={
                    "decision": "reject",
                    "approved_by": "demo_travel_agent",
                    "reason": "Customer requested postponement.",
                }
            ),
            cfg_3,
        )
        print("Delivery Status:", final_3["delivery_status"])
        print("Final Workflow Status:", final_3["workflow_status"])
        print("Final Response:", final_3["final_response"])


if __name__ == "__main__":
    main()
