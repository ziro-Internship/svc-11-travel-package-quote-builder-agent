"""End-to-end tests for the Day 9 LangGraph Plan-and-Execute workflow."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from langgraph.types import Command

from app.graph import build_travel_graph
from app.llm import OfflineLLM
from app.state import create_initial_state
from app.tools.messaging import ApprovalRecord, ApprovalRegistry, DeliveryStore
from app.tools.price_calculator import calc_package_price_data
from scripts.demo_end_to_end import seed_synthetic_dataset

MUNNAR_REQUEST = (
    "Plan a 5-day, 4-night Munnar trip for 4 adults from January 10 to "
    "January 14, 2027, with a 3-star hotel, AC SUV and a budget of INR 60000."
)


def _setup(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "outputs"
    data_dir.mkdir()
    output_dir.mkdir()
    seed_synthetic_dataset(data_dir)
    approvals = ApprovalRegistry()
    deliveries = DeliveryStore()
    sent_calls: list[dict] = []

    def mock_provider(recipient_id: str, pdf_path: Path, text: str) -> dict:
        call = {"recipient_id": recipient_id, "pdf_path": str(pdf_path), "text": text}
        sent_calls.append(call)
        return {
            "provider": "mock_whatsapp",
            "simulated": True,
            "message_id": f"MOCK-{len(sent_calls):04d}",
            "recipient_id": recipient_id,
            "attachment": pdf_path.name,
        }

    graph = build_travel_graph(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=output_dir,
        approval_registry=approvals,
        delivery_store=deliveries,
        messaging_provider=mock_provider,
    )
    return graph, data_dir, output_dir, approvals, deliveries, sent_calls


def test_complete_end_to_end_approve_and_deliver(tmp_path: Path):
    graph, data_dir, _, approvals, _, sent_calls = _setup(tmp_path)
    cfg = {"configurable": {"thread_id": "e2e-approve"}}
    init = create_initial_state(
        MUNNAR_REQUEST,
        request_id="REQ-E2E-1",
        quote_id="QTE-E2E-1",
        recipient_id="SYNTHETIC_001",
    )

    paused = graph.invoke(init, cfg)
    assert paused.get("__interrupt__"), "Graph must pause before external delivery"
    assert sent_calls == [], "No external message may be sent before human approval"

    # Pricing matches deterministic Python calculator exactly
    expected = calc_package_price_data(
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
        data_dir=data_dir,
    )
    assert expected["status"] == "ok"
    assert paused["pricing_breakdown"]["total_price"] == expected["pricing_breakdown"]["total_price"]

    pdf_path = Path(paused["pdf_path"])
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0

    # Verify interrupt payload includes required reviewer fields
    payload = paused["__interrupt__"][0].value
    for key in (
        "quote_id",
        "quote_version",
        "customer_requirements",
        "itinerary",
        "pricing_breakdown",
        "pdf_path",
        "recipient_id",
        "requested_action",
    ):
        assert key in payload

    # Approve and resume
    final = graph.invoke(Command(resume={"decision": "approve", "approved_by": "agent_a"}), cfg)
    assert final["delivery_status"] == "sent"
    assert final["workflow_status"] == "completed"
    assert len(sent_calls) == 1
    assert approvals.get("QTE-E2E-1").payment_approved is False
    assert approvals.get("QTE-E2E-1").calendar_approved is False


def test_incomplete_request_routes_to_clarification_and_resumes(tmp_path: Path):
    graph, _, _, _, _, sent_calls = _setup(tmp_path)
    cfg = {"configurable": {"thread_id": "e2e-clarify"}}
    paused = graph.invoke(
        create_initial_state("Plan a Munnar trip with a 3-star hotel.", quote_id="QTE-CLAR-1"),
        cfg,
    )
    intr = paused["__interrupt__"][0].value
    assert intr["type"] == "clarification_required"
    assert "start_date" in intr["missing_fields"]
    assert "end_date" in intr["missing_fields"]
    assert "adults" in intr["missing_fields"]

    # Provide follow-up details
    paused_approval = graph.invoke(
        Command(resume="2027-01-10 to 2027-01-14 for 4 adults with SUV budget INR 60000"),
        cfg,
    )
    assert paused_approval["__interrupt__"][0].value["type"] == "human_approval_required"
    assert paused_approval["trip_request"]["destination"] == "Munnar"
    assert paused_approval["trip_request"]["adults"] == 4
    assert sent_calls == []


def test_rejected_workflow_does_not_send_message(tmp_path: Path):
    graph, _, _, approvals, _, sent_calls = _setup(tmp_path)
    cfg = {"configurable": {"thread_id": "e2e-reject"}}
    paused = graph.invoke(create_initial_state(MUNNAR_REQUEST, quote_id="QTE-REJ-1"), cfg)
    assert paused["__interrupt__"][0].value["type"] == "human_approval_required"

    final = graph.invoke(
        Command(resume={"decision": "reject", "approved_by": "agent_b", "reason": "Declined"}),
        cfg,
    )
    assert final["approval_status"] == "rejected"
    assert final["delivery_status"] == "not_sent"
    assert final["workflow_status"] == "rejected"
    assert sent_calls == []
    assert approvals.get("QTE-REJ-1").status == "Rejected"


def test_revision_invalidates_previous_approval_and_increments_version(tmp_path: Path):
    graph, _, _, approvals, _, sent_calls = _setup(tmp_path)
    cfg = {"configurable": {"thread_id": "e2e-revise"}}
    paused_v1 = graph.invoke(create_initial_state(MUNNAR_REQUEST, quote_id="QTE-REV-1"), cfg)
    assert paused_v1["quote_version"] == 1

    # Request revision -> invalidates approval and bumps quote_version to 2
    paused_v2 = graph.invoke(
        Command(resume={"decision": "revise", "approved_by": "agent_c", "feedback": "Try 4-star hotel"}),
        cfg,
    )
    assert paused_v2["quote_version"] == 2
    assert paused_v2["approved"] is False
    assert paused_v2["approved_version"] is None
    assert approvals.get("QTE-REV-1").status != "Approved"
    assert sent_calls == []


def test_stale_approval_is_rejected_by_verify_approval_node(tmp_path: Path):
    graph, _, _, approvals, _, sent_calls = _setup(tmp_path)
    from app.nodes import _build_workflow_nodes

    nodes = _build_workflow_nodes(
        llm=OfflineLLM(),
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        approval_registry=approvals,
    )
    # Record stale approval for v1
    approvals.record(
        ApprovalRecord(
            quote_id="QTE-STALE-1",
            approved_version=1,
            status="Approved",
            recipient_id="SYNTHETIC_001",
            pdf_path=str(tmp_path / "outputs" / "QTE-STALE-1_v1.pdf"),
            approved_by="agent_x",
        )
    )
    state = create_initial_state(MUNNAR_REQUEST, quote_id="QTE-STALE-1", recipient_id="SYNTHETIC_001")
    state["quote_version"] = 2
    state["approved"] = True
    state["approved_version"] = 2
    state["pending_action"] = {"requested_action": "send_message"}
    state["pdf_path"] = str(tmp_path / "outputs" / "QTE-STALE-1_v2.pdf")

    update = nodes["verify_approval_node"](state)
    assert update["approval_verified"] is False
    assert update["workflow_status"] == "error"
    assert "stale approval" in update["last_error"].lower()
    assert sent_calls == []


def test_budget_exceeded_stops_safely_when_no_cheaper_option(tmp_path: Path):
    graph, _, _, _, _, sent_calls = _setup(tmp_path)
    cfg = {"configurable": {"thread_id": "e2e-budget"}}
    low_budget_req = (
        "Plan a 5-day, 4-night Munnar trip for 4 adults from January 10 to "
        "January 14, 2027, with a 3-star hotel, AC SUV and a budget of INR 10000."
    )
    out = graph.invoke(create_initial_state(low_budget_req, quote_id="QTE-BUD-1"), cfg)
    assert out["budget_exceeded"] is True
    assert out["workflow_status"] == "error"
    assert not out.get("pdf_path")
    assert sent_calls == []


def test_duplicate_delivery_is_prevented(tmp_path: Path):
    graph, data_dir, output_dir, approvals, deliveries, sent_calls = _setup(tmp_path)
    cfg = {"configurable": {"thread_id": "e2e-dup"}}
    paused = graph.invoke(create_initial_state(MUNNAR_REQUEST, quote_id="QTE-DUP-1"), cfg)
    final = graph.invoke(Command(resume={"decision": "approve", "approved_by": "agent_d"}), cfg)
    assert final["delivery_status"] == "sent"
    assert len(sent_calls) == 1

    # Invoke send_quotation_node again with same state -> duplicate prevented
    from app.nodes import _build_workflow_nodes

    nodes = _build_workflow_nodes(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=output_dir,
        approval_registry=approvals,
        delivery_store=deliveries,
    )
    second = nodes["send_quotation_node"](final)
    assert second["delivery_status"] == "duplicate_prevented"
    assert len(sent_calls) == 1


def test_thread_isolation_between_customers(tmp_path: Path):
    graph, _, _, _, _, _ = _setup(tmp_path)
    cfg_a = {"configurable": {"thread_id": "cust-thread-A"}}
    cfg_b = {"configurable": {"thread_id": "cust-thread-B"}}

    out_a = graph.invoke(
        create_initial_state(MUNNAR_REQUEST, request_id="REQ-A", quote_id="QTE-A"),
        cfg_a,
    )
    out_b = graph.invoke(
        create_initial_state("Plan a Munnar trip for my family.", request_id="REQ-B", quote_id="QTE-B"),
        cfg_b,
    )
    assert out_a["quote_id"] == "QTE-A"
    assert out_b["quote_id"] == "QTE-B"
    assert out_a["__interrupt__"][0].value["type"] == "human_approval_required"
    assert out_b["__interrupt__"][0].value["type"] == "clarification_required"

    snap_a = graph.get_state(cfg_a).values
    snap_b = graph.get_state(cfg_b).values
    assert snap_a["request_id"] == "REQ-A"
    assert snap_b["request_id"] == "REQ-B"
    assert Decimal(str(snap_a["pricing_breakdown"]["total_price"])) > 0
    assert snap_b.get("pricing_breakdown") is None
