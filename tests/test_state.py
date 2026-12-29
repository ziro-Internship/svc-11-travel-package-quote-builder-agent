"""Tests for Day 9 AgentState initialization, updates, reducers, and security."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from app.state import (
    AgentState,
    TRUSTED_APPROVAL_FIELDS,
    create_initial_state,
    sanitize_llm_state_update,
)


def test_agent_state_initialization():
    state = create_initial_state(
        "Plan a Munnar trip from 2027-01-10 to 2027-01-14 for 4 adults.",
        request_id="REQ-TEST-1",
        quote_id="QTE-TEST-1",
    )
    assert state["request_id"] == "REQ-TEST-1"
    assert state["quote_id"] == "QTE-TEST-1"
    assert state["quote_version"] == 1
    assert state["approved"] is False
    assert state["approval_status"] == "pending"
    assert state["approved_version"] is None
    assert state["delivery_status"] == "not_sent"
    assert state["workflow_status"] == "started"
    assert state["retry_count"] == 0
    assert state["errors"] == []
    assert state["plan"] == []
    assert state["current_step"] == 0
    assert state["completed_steps"] == []
    assert state["hotel_options"] == []
    assert state["transport_options"] == []
    assert state["sightseeing_options"] == []
    assert len(state["messages"]) == 1
    assert isinstance(state["messages"][0], HumanMessage)


def test_state_is_json_serializable_excluding_messages():
    state = create_initial_state("Hello Munnar", request_id="REQ-SER-1")
    non_message_state = {k: v for k, v in state.items() if k != "messages"}
    serialized = json.dumps(non_message_state)
    loaded = json.loads(serialized)
    assert loaded["request_id"] == "REQ-SER-1"
    assert loaded["approved"] is False


def test_message_history_preservation_via_add_messages():
    m1 = HumanMessage(content="First message")
    m2 = AIMessage(content="First reply")
    m3 = HumanMessage(content="Follow-up details")
    merged = add_messages([m1], [m2])
    merged = add_messages(merged, [m3])
    assert len(merged) == 3
    assert [m.content for m in merged] == [
        "First message",
        "First reply",
        "Follow-up details",
    ]


def test_sanitize_llm_state_update_blocks_trusted_approval_fields():
    untrusted_update = {
        "trip_request": {"destination": "Munnar"},
        "approved": True,
        "approval_status": "approved",
        "approved_by": "llm_spoof",
        "approved_at": "2027-01-01T00:00:00Z",
        "approved_version": 1,
        "approval_verified": True,
        "delivery_status": "sent",
        "delivery_reference": "FAKE-123",
        "delivery_result": {"delivered": True},
    }
    clean = sanitize_llm_state_update(untrusted_update)
    assert clean == {"trip_request": {"destination": "Munnar"}}
    for protected in TRUSTED_APPROVAL_FIELDS:
        assert protected not in clean


def test_agent_state_annotations_include_required_fields():
    required = {
        "messages",
        "request_id",
        "raw_request",
        "trip_request",
        "missing_fields",
        "plan",
        "current_step",
        "completed_steps",
        "hotel_options",
        "transport_options",
        "sightseeing_options",
        "selected_hotel",
        "selected_transport",
        "itinerary",
        "pricing_breakdown",
        "budget_exceeded",
        "quote_id",
        "quote_version",
        "pdf_path",
        "pending_action",
        "approved",
        "approval_status",
        "approved_version",
        "revision_feedback",
        "delivery_status",
        "workflow_status",
        "retry_count",
        "errors",
    }
    missing = required - set(AgentState.__annotations__.keys())
    assert not missing, f"Missing AgentState fields: {sorted(missing)}"
