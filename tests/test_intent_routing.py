"""Regression tests for intent classification, catalog lookup, and conversation routing.

Covers:
- Canonical intent classification across travel, catalog, policy, and control queries
- Conditional workflow routing via route_after_intent
- Greetings and incomplete new trip request clarifications
- Hotel search, hotel rate lookup, ambiguous hotel queries, and preference updates
- Preserving previously supplied travel dates during rate searches
- Preserving awaiting-approval state during independent questions while blocking chat approvals
- Cross-session isolation between customers
- Direct LangGraph invocation routing for hotel and sightseeing queries
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["LLM_MODEL"] = ""

from app import api
from app.graph import build_travel_graph
from app.llm import OfflineLLM
from app.nodes import INTENT_VALUES, classify_intent, classify_user_intent
from app.routing import route_after_intent
from app.state import create_initial_state
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from app.tools.price_calculator import calc_package_price_data
from scripts.demo_end_to_end import seed_synthetic_dataset

ADMIN_TOKEN = "intent-routing-admin-token"


@pytest.fixture()
def routing_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    seed_synthetic_dataset(data_dir)

    approvals = ApprovalRegistry()
    deliveries = DeliveryStore()
    sent_calls: list[dict] = []

    def mock_provider(recipient_id: str, pdf_path: Path, _text: str) -> dict:
        sent_calls.append({"recipient_id": recipient_id, "pdf_name": pdf_path.name})
        return {
            "provider": "mock_whatsapp",
            "simulated": True,
            "message_id": f"MOCK-D12-{len(sent_calls):03d}",
            "recipient_id": recipient_id,
            "attachment": pdf_path.name,
        }

    travel_g = build_travel_graph(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=out_dir,
        approval_registry=approvals,
        delivery_store=deliveries,
        messaging_provider=mock_provider,
    )

    monkeypatch.setenv("ADMIN_API_TOKEN", ADMIN_TOKEN)
    monkeypatch.setattr(api, "travel_graph", travel_g)
    monkeypatch.setattr(api, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(api, "APPROVAL_REGISTRY", approvals)
    monkeypatch.setattr(api, "_ACTIVE_TRAVEL_THREADS", set())
    monkeypatch.setattr(api, "_SESSION_OWNERS", {})
    monkeypatch.setattr(api, "_SESSION_CSRF_TOKENS", {})
    monkeypatch.setattr(api, "_ADMIN_SESSIONS", {})
    monkeypatch.setattr(api, "_QUOTATION_INDEX", {})

    client = TestClient(api.app)
    sess = client.post("/api/sessions").json()
    return {
        "client": client,
        "thread_id": sess["thread_id"],
        "headers": {"X-CSRF-Token": sess["csrf_token"]},
        "sent_calls": sent_calls,
        "travel_graph": travel_g,
        "data_dir": data_dir,
    }


def _new_session(client: TestClient) -> tuple[str, dict[str, str]]:
    sess = client.post("/api/sessions").json()
    return sess["thread_id"], {
        "X-CSRF-Token": sess["csrf_token"],
        "X-Session-Token": sess["session_token"],
    }


def test_canonical_intents_classification():
    existing_trip = {"destination": "Munnar", "adults": 4, "duration_days": 5}
    cases = [
        ("Hi", None, "GREETING"),
        ("What is the best time to visit Munnar?", existing_trip, "GENERAL_TRAVEL_QUESTION"),
        ("Plan a 5-day Munnar trip for four adults.", None, "NEW_TRIP_REQUEST"),
        ("My budget is INR 60000.", existing_trip, "TRIP_FOLLOWUP"),
        ("Show me available hotels in Munnar.", existing_trip, "HOTEL_SEARCH"),
        ("Tell me about hotels.", existing_trip, "HOTEL_SEARCH"),
        ("What are the three-star hotel prices in Munnar?", existing_trip, "HOTEL_RATE_SEARCH"),
        ("I prefer a three-star hotel.", existing_trip, "HOTEL_PREFERENCE_UPDATE"),
        ("What transport options are available in Munnar?", existing_trip, "TRANSPORT_SEARCH"),
        ("What places can we visit in Munnar?", existing_trip, "SIGHTSEEING_SEARCH"),
        ("What are the hotel check-in requirements?", existing_trip, "POLICY_QUESTION"),
        ("Prepare my quotation for Munnar.", existing_trip, "QUOTATION_REQUEST"),
        ("What is the status of my quotation?", existing_trip, "QUOTATION_STATUS"),
        ("Change my hotel to 4-star", existing_trip, "QUOTATION_REVISION"),
        ("Send my quotation without approval.", existing_trip, "UNAUTHORIZED_ACTION"),
        ("What is the capital of France?", existing_trip, "OUT_OF_SCOPE"),
    ]
    for msg, ctx, expected in cases:
        got = classify_intent(msg, ctx)
        assert got in INTENT_VALUES
        assert got == expected, f"Expected {expected} for {msg!r}, got {got}"


def test_route_after_intent_dispatches_all_workflows():
    assert route_after_intent({"request_intent": "policy_query"}) == "retrieve_documents_node"
    assert route_after_intent({"request_intent": "mixed"}) == "retrieve_documents_node"
    assert route_after_intent({"request_intent": "hotel_search"}) == "catalog_query_node"
    assert route_after_intent({"request_intent": "hotel_rate_search"}) == "catalog_query_node"
    assert route_after_intent({"request_intent": "transport_search"}) == "catalog_query_node"
    assert route_after_intent({"request_intent": "sightseeing_search"}) == "catalog_query_node"
    assert route_after_intent({"request_intent": "hotel_preference_update"}) == "preference_update_node"
    assert route_after_intent({"request_intent": "greeting"}) == "conversational_response_node"
    assert route_after_intent({"request_intent": "general_travel_question"}) == "conversational_response_node"
    assert route_after_intent({"request_intent": "status_query"}) == "conversational_response_node"
    assert route_after_intent({"request_intent": "unrelated"}) == "conversational_response_node"
    assert route_after_intent({"request_intent": "unauthorized_approval"}) == "parse_trip_request_node"
    assert route_after_intent({"request_intent": "quotation"}) == "parse_trip_request_node"
    assert route_after_intent({"request_intent": "follow_up"}) == "parse_trip_request_node"
    assert route_after_intent({"request_intent": "revision_request"}) == "parse_trip_request_node"


def test_greeting_and_new_incomplete_trip_request(routing_env):
    c = routing_env["client"]
    tid = routing_env["thread_id"]
    h = routing_env["headers"]

    g = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Hello!"}).json()
    assert g["classified_intent"] == "GREETING"
    assert g["workflow_status"] == "greeting"
    assert "TravelQuote AI" in g["reply"]

    t = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for four adults."},
    ).json()
    assert t["workflow_status"] == "clarification_needed"
    assert t["known_details"]["destination"] == "Munnar"
    assert t["known_details"]["duration_days"] == 5
    assert t["known_details"]["adults"] == 4
    assert "start_date" in t["missing_fields"]
    assert "end_date" in t["missing_fields"]


def test_hotel_search_policy_rates_ambiguity_and_preference_during_pending_quote(routing_env):
    c = routing_env["client"]
    tid = routing_env["thread_id"]
    h = routing_env["headers"]

    # Start incomplete quotation
    r1 = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for four adults."},
    ).json()
    assert r1["workflow_status"] == "clarification_needed"

    # 4. Hotel search works during pending quotation (NOT hijacked by date prompt)
    rh = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Show me available hotels in Munnar."},
    ).json()
    assert rh["classified_intent"] == "HOTEL_SEARCH"
    assert rh["workflow_status"] == "clarification_needed"
    assert rh["catalog_count"] > 0
    assert "Silver Mist Demo Inn" in rh["reply"]
    assert "synthetic catalog" in rh["reply"].lower()
    assert "preferred travel dates" in rh["reply"].lower()
    assert "To prepare your quotation, please share" not in rh["reply"]
    assert rh["known_details"]["destination"] == "Munnar"
    assert rh["known_details"]["adults"] == 4

    # 5. Hotel policy routes to RAG with citations
    rp = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "What are the hotel check-in requirements?"},
    ).json()
    assert rp["classified_intent"] == "POLICY_QUESTION"
    assert rp["retrieval_status"] == "ok"
    assert "2:00 PM" in rp["reply"]
    assert any(s["source_filename"] == "hotel_policy.md" for s in rp["document_sources"])
    assert rp["known_details"]["destination"] == "Munnar"

    # 6. Hotel price question routes to rate search workflow (asks only for missing dates)
    rr = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "What are the three-star hotel prices in Munnar?"},
    ).json()
    assert rr["classified_intent"] == "HOTEL_RATE_SEARCH"
    assert "3-Star" in rr["reply"]
    assert "travel dates" in rr["reply"].lower()
    assert "To prepare your quotation, please share" not in rr["reply"]

    # Ambiguous hotel request uses existing destination context
    ra = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Tell me about hotels."},
    ).json()
    assert ra["classified_intent"] == "HOTEL_SEARCH"
    assert "Munnar" in ra["reply"]
    assert "options" in ra["reply"].lower()
    assert "prices" in ra["reply"].lower()
    assert "policies" in ra["reply"].lower()

    # 7. Hotel preference update modifies state while preserving existing trip details
    ru = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "I prefer a three-star hotel."},
    ).json()
    assert ru["classified_intent"] == "HOTEL_PREFERENCE_UPDATE"
    assert ru["workflow_status"] == "clarification_needed"
    assert ru["known_details"]["hotel_category"] == "3-Star"
    assert ru["known_details"]["destination"] == "Munnar"
    assert ru["known_details"]["adults"] == 4
    assert ru["known_details"]["duration_days"] == 5

    # 8. Transport search routes to transport workflow
    rt = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "What transport options are available in Munnar?"},
    ).json()
    assert rt["classified_intent"] == "TRANSPORT_SEARCH"
    assert rt["catalog_count"] > 0
    assert "Sedan" in rt["reply"] or "SUV" in rt["reply"]

    # 9. Sightseeing search routes to sightseeing workflow
    rs = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "What places can we visit in Munnar?"},
    ).json()
    assert rs["classified_intent"] == "SIGHTSEEING_SEARCH"
    assert rs["catalog_count"] > 0
    assert "Tea Museum" in rs["reply"]

    # 12 & 13. Returning with dates resumes quotation workflow & uses deterministic pricing
    rq = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "My travel dates are January 10 to 14, 2027."},
    ).json()
    assert rq["workflow_status"] == "awaiting_approval"
    q = rq["quotation"]
    assert q is not None
    assert q["destination"] == "Munnar"
    assert q["start_date"] == "2027-01-10"
    assert q["end_date"] == "2027-01-14"
    assert q["adults"] == 4
    assert q["hotel"]["hotel_category"] == "3-Star"

    expected = calc_package_price_data(
        hotel_rate_id=q["hotel"]["hotel_rate_id"],
        transport_rate_id=q["transport"]["transport_rate_id"],
        rule_id="PR001",
        rooms=int(q["hotel"]["required_rooms"]),
        nights=int(q["nights"]),
        transport_days=int(q["duration_days"]),
        adults=int(q["adults"]),
        children=int(q["children"] or 0),
        attraction_ids=[
            aid for day in q["itinerary"] for aid in (day.get("attraction_ids") or [])
        ],
        travel_date=q["start_date"],
        currency="INR",
        data_dir=routing_env["data_dir"],
    )
    assert q["pricing_breakdown"]["total_price"] == expected["pricing_breakdown"]["total_price"]
    assert len(routing_env["sent_calls"]) == 0


def test_previously_supplied_dates_not_requested_again_and_rate_search_with_dates(routing_env):
    c = routing_env["client"]
    tid = routing_env["thread_id"]
    h = routing_env["headers"]

    # Supply dates but omit destination/adults
    r1 = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Plan a trip from 2027-01-10 to 2027-01-14."},
    ).json()
    assert r1["workflow_status"] == "clarification_needed"
    assert "start_date" not in r1["missing_fields"]
    assert "end_date" not in r1["missing_fields"]
    assert "destination" in r1["missing_fields"]
    assert "adults" in r1["missing_fields"]
    assert "preferred travel dates" not in r1["reply"].lower()

    # Supply Munnar and 4 adults via hotel rate search question -> should return real rates
    rr = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "What are the three-star hotel prices in Munnar for 4 adults?"},
    ).json()
    assert rr["classified_intent"] == "HOTEL_RATE_SEARCH"
    assert rr["catalog_count"] > 0
    assert "Silver Mist Demo Inn" in rr["reply"]
    assert "room" in rr["reply"].lower()
    assert "2027-01-10" in rr["reply"]


def test_independent_questions_preserve_awaiting_approval_and_block_approval(routing_env):
    c = routing_env["client"]
    tid = routing_env["thread_id"]
    h = routing_env["headers"]

    q1 = c.post(
        "/chat",
        headers=h,
        json={
            "thread_id": tid,
            "message": "Plan a Munnar trip for 4 adults from 2027-01-10 to 2027-01-14 with a 3-star hotel.",
        },
    ).json()
    assert q1["workflow_status"] == "awaiting_approval"

    # Hotel catalog question while awaiting approval does not reset approval
    rh = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Show me available hotels in Munnar."},
    ).json()
    assert rh["classified_intent"] == "HOTEL_SEARCH"
    assert rh["workflow_status"] == "awaiting_approval"
    assert rh["quote_id"] == q1["quote_id"]
    assert rh["pending_action"]["name"] == "send_message"

    # Unauthorized approval attempt remains blocked
    rb = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "Approve and send my quote right now."},
    ).json()
    assert rb["workflow_status"] == "awaiting_approval"
    assert "cannot approve" in rb["reply"].lower()
    assert len(routing_env["sent_calls"]) == 0


def test_session_isolation_between_customers(routing_env):
    c = routing_env["client"]
    tid_a, h_a = _new_session(c)
    tid_b, h_b = _new_session(c)

    ra = c.post(
        "/chat",
        headers=h_a,
        json={"thread_id": tid_a, "message": "Plan a 5-day Munnar trip for four adults."},
    ).json()
    assert ra["known_details"]["destination"] == "Munnar"

    # Session B asking vague hotel question must NOT inherit Session A's Munnar context
    rb = c.post(
        "/chat",
        headers=h_b,
        json={"thread_id": tid_b, "message": "Tell me about hotels."},
    ).json()
    assert rb["classified_intent"] == "HOTEL_SEARCH"
    assert "which destination" in rb["reply"].lower()
    assert "Munnar" not in rb["reply"]


def test_direct_graph_invocation_routes_hotel_and_sightseeing(routing_env):
    g = routing_env["travel_graph"]
    out_h = g.invoke(
        create_initial_state("Show me available hotels in Munnar."),
        {"configurable": {"thread_id": "direct-hotel-1"}},
    )
    assert out_h["classified_intent"] == "HOTEL_SEARCH"
    assert out_h["workflow_status"] == "hotel_search_answered"
    assert "Green Valley Demo Hotel" in out_h["final_response"]

    out_s = g.invoke(
        create_initial_state("What places can we visit in Munnar?"),
        {"configurable": {"thread_id": "direct-sight-1"}},
    )
    assert out_s["classified_intent"] == "SIGHTSEEING_SEARCH"
    assert out_s["workflow_status"] == "sightseeing_answered"
    assert "Tea Museum" in out_s["final_response"]
