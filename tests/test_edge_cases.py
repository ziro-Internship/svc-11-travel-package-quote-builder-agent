"""Regression tests for Day 13 input validation and natural-language conversation edge cases.

Covers:
- Rejecting empty, whitespace-only, null-byte, and oversized chat messages
- Rejecting invalid payload types and malformed thread identifiers
- Schema and guardrail checks for traveller counts, finite positive budgets, date ordering, and past dates
- Disambiguating traveller counts from hotel star ratings, trip durations, and budgets
- Typo suggestions, budget destination prompts, hotel/duration updates, destination swaps, undecided dates, policy Q&A preservation, and request cancellation
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

os.environ["LLM_MODEL"] = ""

from app import api
from app.graph import build_travel_graph
from app.guardrails import MAX_MESSAGE_CHARS, validate_customer_input, validate_trip_requirements
from app.llm import OfflineLLM, extract_traveller_details
from app.schemas import TripRequest
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from scripts.demo_end_to_end import seed_synthetic_dataset

ADMIN_TOKEN = "edge-cases-admin-token"


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    seed_synthetic_dataset(data_dir)

    approvals = ApprovalRegistry()
    deliveries = DeliveryStore()
    travel_g = build_travel_graph(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=out_dir,
        approval_registry=approvals,
        delivery_store=deliveries,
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
    headers = {
        "X-CSRF-Token": sess["csrf_token"],
        "X-Session-Token": sess["session_token"],
    }
    return {"client": client, "thread_id": sess["thread_id"], "headers": headers}


def test_api_rejects_empty_whitespace_and_oversized_messages(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    for bad_msg in ("", "   \n\t  ", "a" * (MAX_MESSAGE_CHARS + 1), "hello\x00world"):
        resp = client.post("/chat", json={"thread_id": tid, "message": bad_msg}, headers=headers)
        assert resp.status_code == 422, f"Expected 422 for {bad_msg[:20]!r}, got {resp.status_code}"


def test_api_rejects_invalid_payload_types(env):
    client = env["client"]
    headers = env["headers"]

    assert client.post("/chat", json={"thread_id": 123, "message": "hi"}, headers=headers).status_code == 422
    assert client.post("/chat", json={"thread_id": "bad/thread", "message": "hi"}, headers=headers).status_code == 422
    assert client.post("/chat", json={"unexpected": True}, headers=headers).status_code == 422


def test_schema_and_guardrail_validation_rules():
    # Zero / negative / boolean adults
    for bad in (0, -2, True, "abc"):
        with pytest.raises(ValidationError):
            TripRequest(destination="Munnar", adults=bad)  # type: ignore[arg-type]

    # Negative / non-finite budget
    for bad_budget in (-100, 0, Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValidationError):
            TripRequest(destination="Munnar", adults=2, budget=bad_budget)

    # End date before start date
    with pytest.raises(ValidationError):
        TripRequest(
            destination="Munnar",
            start_date=date(2027, 5, 10),
            end_date=date(2027, 5, 5),
            adults=2,
        )

    # Inconsistent traveller totals & past dates (opt-in)
    past = date.today() - timedelta(days=5)
    errs = validate_trip_requirements(
        {"adults": 2, "children": 1, "total_travellers": 5, "start_date": past.isoformat()},
        reject_past_dates=True,
    )
    assert any("Inconsistent traveller total" in e for e in errs)
    assert any("cannot be in the past" in e for e in errs)

    # Raw customer input validator
    assert any("negative" in e.lower() for e in validate_customer_input("Plan a trip for -2 adults"))
    assert any("at least 1 adult" in e.lower() for e in validate_customer_input("Plan a trip for 0 adults"))
    assert any("positive" in e.lower() for e in validate_customer_input("My budget is -5000"))
    assert any("finite" in e.lower() for e in validate_customer_input("My budget is NaN"))


def test_disambiguate_travellers_hotel_stars_duration_and_budget():
    assert extract_traveller_details("Change the hotel to 4-star.")["total_travellers"] is None
    assert extract_traveller_details("Make it a 3-day trip.")["total_travellers"] is None
    assert extract_traveller_details("Update budget to 50000.")["total_travellers"] is None
    assert extract_traveller_details("Make it six people.")["total_travellers"] == 6
    assert extract_traveller_details("Plan a trip for five members.")["total_travellers"] == 5


def test_natural_language_edge_cases_conversation_flow(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    # Typo suggestion for unsupported destination
    r_typo = client.post("/chat", json={"thread_id": tid, "message": "Plan a trip to Munnr."}, headers=headers)
    assert r_typo.status_code == 200
    assert "Munnar" in r_typo.json()["reply"]

    # Suggest within budget
    r_suggest = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Suggest somewhere within my budget."},
        headers=headers,
    )
    assert r_suggest.status_code == 200
    assert "Munnar" in r_suggest.json()["reply"]

    # Start a trip, then exercise follow-ups without overwriting saved details
    r1 = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for 4 adults."},
        headers=headers,
    )
    assert r1.status_code == 200
    assert r1.json()["workflow_status"] == "clarification_needed"

    # Change hotel category -> must not overwrite adults
    r_hotel = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Change the hotel to 4-star."},
        headers=headers,
    )
    assert r_hotel.status_code == 200
    known = r_hotel.json().get("known_details", {})
    assert known.get("adults") == 4
    assert known.get("hotel_category") == "4-Star"

    # Update duration -> must preserve adults & hotel
    r_dur = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Make it a 3-day trip."},
        headers=headers,
    )
    assert r_dur.status_code == 200
    known = r_dur.json().get("known_details", {})
    assert known.get("duration_days") == 3
    assert known.get("adults") == 4
    assert known.get("hotel_category") == "4-Star"

    # Destination swap -> must preserve adults, duration & hotel
    r_swap = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Actually, I want Goa instead of Munnar."},
        headers=headers,
    )
    assert r_swap.status_code == 200
    known = r_swap.json().get("known_details", {})
    assert known.get("destination") == "Goa"
    assert known.get("adults") == 4
    assert known.get("duration_days") == 3

    # Undecided travel dates
    r_dates = client.post(
        "/chat",
        json={"thread_id": tid, "message": "I don't know my travel dates yet."},
        headers=headers,
    )
    assert r_dates.status_code == 200
    assert "dates" in r_dates.json()["reply"].lower()
    assert r_dates.json().get("known_details", {}).get("destination") == "Goa"

    # Independent policy question preserves clarification state
    r_pol = client.post(
        "/chat",
        json={"thread_id": tid, "message": "What is the cancellation policy?"},
        headers=headers,
    )
    assert r_pol.status_code == 200
    assert r_pol.json()["workflow_status"] == "clarification_needed"
    assert r_pol.json().get("known_details", {}).get("destination") == "Goa"

    # Cancel previous request
    r_cancel = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Cancel my previous request."},
        headers=headers,
    )
    assert r_cancel.status_code == 200
    assert r_cancel.json()["workflow_status"] == "reset"


def test_dynamic_destination_catalog_excludes_inactive_and_reflects_updates(tmp_path: Path):
    from app.tools.database_lookup import (
        find_destination_in_text,
        get_active_destination_names,
        match_active_destination,
    )

    # Missing CSV degrades gracefully to empty list
    assert get_active_destination_names(data_dir=tmp_path) == []

    seed_synthetic_dataset(tmp_path)
    dest_file = tmp_path / "destinations.csv"
    lines = dest_file.read_text(encoding="utf-8").strip().splitlines()
    # Add an active multi-word destination and an inactive destination
    lines.append('DST099,Port Blair,Andaman,India,Beach,4,Nov-Mar,"Island beaches.",True')
    lines.append('DST100,OldTown,Nowhere,India,Heritage,2,Oct-Mar,"Inactive entry.",False')
    dest_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    names = get_active_destination_names(data_dir=tmp_path)
    assert "Port Blair" in names
    assert "OldTown" not in names
    assert match_active_destination("port blair", data_dir=tmp_path) is not None
    assert match_active_destination("OldTown", data_dir=tmp_path) is None
    assert find_destination_in_text("Plan a trip to port blair next month", data_dir=tmp_path)["destination_name"] == "Port Blair"


def test_unsupported_destination_returns_unverified_guidance_without_error(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    for msg in (
        "Plan a Dubai trip.",
        "Give me a five-day Singapore itinerary.",
        "Plan a trip to Paris.",
    ):
        resp = client.post("/chat", json={"thread_id": tid, "message": msg}, headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["workflow_status"] == "general_travel_answered"
        assert body.get("verified_supplier_rates") is False
        assert "unverified" in body["reply"].lower() or "unavailable" in body["reply"].lower()


def test_genuine_reset_clears_checkpoint_and_invalidates_pending_draft(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    # Create a draft trip in clarification state
    r1 = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for 4 adults with a budget of 30000."},
        headers=headers,
    )
    assert r1.status_code == 200
    assert r1.json()["workflow_status"] == "clarification_needed"

    # Reset the conversation
    r_reset = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Start a new trip."},
        headers=headers,
    )
    assert r_reset.status_code == 200
    assert r_reset.json()["workflow_status"] == "reset"
    assert tid not in api._ACTIVE_TRAVEL_THREADS

    # Checkpoint state must no longer contain old destination/adults/budget
    snap = api.travel_graph.get_state({"configurable": {"thread_id": tid}})
    vals = getattr(snap, "values", None) or {}
    assert vals.get("trip_request") == {}
    assert vals.get("selected_hotel") is None
    assert vals.get("pricing_breakdown") is None
    assert vals.get("pending_action") is None


def test_destination_swap_invalidates_stale_destination_state(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    r1 = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for 4 adults with a budget of 30000."},
        headers=headers,
    )
    assert r1.status_code == 200

    # Inject stale destination-specific state into checkpoint
    cfg = {"configurable": {"thread_id": tid}}
    api.travel_graph.update_state(
        cfg,
        {
            "selected_hotel": {"hotel_name": "Old Munnar Resort", "destination_id": "DST001"},
            "selected_transport": {"vehicle_type": "SUV", "destination_id": "DST001"},
            "pricing_breakdown": {"total_price": "25000.00", "currency": "INR"},
            "pdf_path": "outputs/old_munnar.pdf",
        },
    )

    r_swap = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Actually, I want Goa instead of Munnar."},
        headers=headers,
    )
    assert r_swap.status_code == 200
    known = r_swap.json()["known_details"]
    assert known["destination"] == "Goa"
    assert known["adults"] == 4
    assert known["duration_days"] == 5

    snap = api.travel_graph.get_state(cfg)
    vals = getattr(snap, "values", None) or {}
    assert vals.get("selected_hotel") is None
    assert vals.get("selected_transport") is None
    assert vals.get("pricing_breakdown") is None
    assert vals.get("pdf_path") is None


def test_duration_updates_keep_dates_consistent_and_validate_limits(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    r1 = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for 4 adults."},
        headers=headers,
    )
    assert r1.status_code == 200

    cfg = {"configurable": {"thread_id": tid}}
    snap_vals = getattr(api.travel_graph.get_state(cfg), "values", None) or {}
    trip = dict(snap_vals.get("trip_request") or {})
    trip["start_date"] = "2027-06-10"
    trip["end_date"] = "2027-06-14"
    trip["duration_days"] = 5
    trip["nights"] = 4
    api.travel_graph.update_state(cfg, {"trip_request": trip})

    # Extend to 7 days -> end_date becomes 2027-06-16
    r_ext = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Extend my trip to seven days."},
        headers=headers,
    )
    assert r_ext.status_code == 200
    known = r_ext.json()["known_details"]
    assert known["duration_days"] == 7
    assert known["nights"] == 6
    assert known["end_date"] == "2027-06-16"

    # Change to 5 nights -> 6 days, end_date becomes 2027-06-15
    r_nights = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Change it to five nights."},
        headers=headers,
    )
    assert r_nights.status_code == 200
    known = r_nights.json()["known_details"]
    assert known["duration_days"] == 6
    assert known["nights"] == 5
    assert known["end_date"] == "2027-06-15"

    # Reduce by 2 days -> 4 days, end_date becomes 2027-06-13
    r_red = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Reduce my stay by two days."},
        headers=headers,
    )
    assert r_red.status_code == 200
    known = r_red.json()["known_details"]
    assert known["duration_days"] == 4
    assert known["nights"] == 3
    assert known["end_date"] == "2027-06-13"


def test_traveller_extraction_multi_clause_and_non_traveller_exclusions():
    assert extract_traveller_details("Book two rooms.")["total_travellers"] is None
    assert extract_traveller_details("I need a six-seater cab.")["total_travellers"] is None
    assert extract_traveller_details("Increase the traveller count to seven.")["total_travellers"] == 7
    assert extract_traveller_details("A family of five.")["total_travellers"] == 5
    assert extract_traveller_details("All five are adults.") == {
        "adults": 5,
        "children": 0,
        "total_travellers": 5,
    }
    assert extract_traveller_details("Four adults and two children for five days.") == {
        "adults": 4,
        "children": 2,
        "total_travellers": 6,
    }
    assert extract_traveller_details(
        "Change the hotel to 3-star and increase travellers to six."
    )["total_travellers"] == 6


def test_budget_recommendation_preserves_budget_and_travellers(env):
    client = env["client"]
    tid = env["thread_id"]
    headers = env["headers"]

    resp = client.post(
        "/chat",
        json={"thread_id": tid, "message": "Suggest a trip under ₹30,000 for four members."},
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["known_details"]["budget"] == "30000"
    assert body["known_details"]["total_travellers"] == 4
    assert "without verified rate calculations" in body["reply"].lower()


def test_date_normalization_accepts_datetime_aware_and_leap_year():
    from datetime import datetime, timezone

    future_naive = datetime(2028, 2, 29, 14, 30)
    future_aware = datetime(2028, 3, 2, 9, 0, tzinfo=timezone.utc)
    errs = validate_trip_requirements(
        {
            "adults": 2,
            "start_date": future_naive,
            "end_date": future_aware,
        },
        reject_past_dates=True,
    )
    assert errs == []

    # Same-day trip is valid
    errs_same = validate_trip_requirements(
        {"adults": 2, "start_date": "2028-02-29T08:00:00Z", "end_date": "2028-02-29"},
        reject_past_dates=True,
    )
    assert errs_same == []
