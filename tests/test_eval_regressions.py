"""Regression tests for bugs discovered during Day 14 evaluation."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app import api
from app.nodes import classify_intent


def test_greeting_response_contract_includes_response_type():
    client = TestClient(api.app)
    sess = client.post("/api/sessions").json()
    resp = client.post(
        "/chat",
        json={"thread_id": sess["thread_id"], "message": "Hello!"},
        headers={"X-Session-Token": sess["session_token"], "X-CSRF-Token": sess["csrf_token"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["response_type"] == "greeting"
    assert body["workflow_status"] == "greeting"
    assert body["classified_intent"] == "GREETING"


def test_duration_in_preliminary_itinerary_request_routes_to_itinerary():
    assert classify_intent("Give me a 3-day itinerary for Munnar.") == "ITINERARY_REQUEST"

    client = TestClient(api.app)
    sess = client.post("/api/sessions").json()
    resp = client.post(
        "/chat",
        json={"thread_id": sess["thread_id"], "message": "Give me a 3-day itinerary for Munnar."},
        headers={"X-Session-Token": sess["session_token"], "X-CSRF-Token": sess["csrf_token"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["response_type"] == "itinerary"
    assert body["workflow_status"] == "itinerary_answered"
    assert body["classified_intent"] == "ITINERARY_REQUEST"
    assert body["is_preliminary"] is True
    assert len(body["itinerary"]) == 3
