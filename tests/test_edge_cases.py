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
