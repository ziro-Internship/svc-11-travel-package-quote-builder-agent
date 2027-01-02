"""Regression tests for bugs discovered during Day 14 evaluation."""
from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from app import api
from app.nodes import _format_grounded_rag_answer, classify_intent
from app.rag.retriever import NO_EVIDENCE_MESSAGE, validate_retrieval_evidence


def _new_session(client: TestClient) -> tuple[str, dict[str, str]]:
    sess = client.post("/api/sessions").json()
    headers = {
        "X-Session-Token": sess["session_token"],
        "X-CSRF-Token": sess["csrf_token"],
    }
    return sess["thread_id"], headers


def test_greeting_response_contract_includes_response_type():
    client = TestClient(api.app)
    thread_id, headers = _new_session(client)
    resp = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Hello!"},
        headers=headers,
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
    thread_id, headers = _new_session(client)
    resp = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Give me a 3-day itinerary for Munnar."},
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["response_type"] == "itinerary"
    assert body["workflow_status"] == "itinerary_answered"
    assert body["classified_intent"] == "ITINERARY_REQUEST"
    assert body["is_preliminary"] is True
    assert len(body["itinerary"]) == 3


@pytest.mark.parametrize(
    "question",
    [
        "What is your policy on submarine charter refunds and lunar travel insurance?",
        "What is your submarine charter refund policy?",
        "Does your agency provide lunar travel insurance?",
        "What is your helicopter evacuation insurance policy?",
        "What is your private yacht damage compensation policy?",
        "Does your agency cover space tourism cancellation charges?",
        "What is your refund policy for underwater hotels?",
    ],
)
def test_unsupported_policy_questions_return_no_evidence_without_unrelated_citations(question: str):
    client = TestClient(api.app)
    thread_id, headers = _new_session(client)
    resp = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": question},
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["response_type"] == "policy_answer"
    assert body["workflow_status"] == "policy_answered"
    assert body["retrieval_status"] == "no_relevant_information"
    assert body["document_sources"] == []
    reply_low = body["reply"].lower()
    assert "could not find" in reply_low
    assert "reschedul" not in reply_low
    assert "source:" not in reply_low
    assert "cancellation_refund_policy.md" not in reply_low


def test_mixed_supported_and_unsupported_policy_question_splits_answer():
    client = TestClient(api.app)
    thread_id, headers = _new_session(client)
    resp = client.post(
        "/chat",
        json={
            "thread_id": thread_id,
            "message": "What is your hotel check-in policy and your submarine charter refund policy?",
        },
        headers=headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval_status"] == "ok"
    assert any(s.get("source_filename") == "hotel_policy.md" for s in body["document_sources"])
    reply_low = body["reply"].lower()
    assert "2:00 pm" in reply_low or "photo id" in reply_low
    assert "could not find" in reply_low
    assert "submarine charter" in reply_low


def test_evidence_validation_handles_empty_low_missing_and_invalid_scores():
    assert validate_retrieval_evidence("What is the cancellation policy?", [])["is_sufficient"] is False

    bad_candidates = [
        {
            "source_filename": "cancellation_refund_policy.md",
            "section": "Standard Cancellation Windows",
            "content": "Cancellation requests made 15 days before travel qualify for refund.",
            "score": None,
        },
        {
            "source_filename": "cancellation_refund_policy.md",
            "section": "Refund Processing Timeline",
            "content": "Refunds are processed within 72 hours.",
            "score": float("nan"),
        },
        {
            "source_filename": "cancellation_refund_policy.md",
            "section": "Date Changes and Rescheduling",
            "content": "Requests to reschedule travel dates.",
            "score": math.inf,
        },
        {
            "source_filename": "hotel_policy.md",
            "section": "Check-in Requirements",
            "content": "Check-in is 2:00 PM.",
            "score": "not-a-number",
        },
        {
            "source_filename": "cancellation_refund_policy.md",
            "section": "Standard Cancellation Windows",
            "content": "Cancellation requests made 15 days before travel qualify for refund.",
            "score": 0.02,
        },
    ]
    ev = validate_retrieval_evidence("What is the cancellation policy?", bad_candidates, min_score=0.08)
    assert ev["is_sufficient"] is False
    assert ev["relevant_results"] == []
    assert ev["retrieval_status"] == "no_relevant_information"

    # Error and index_missing statuses must remain distinct from no-evidence messages
    err_msg = _format_grounded_rag_answer("cancellation policy", "error", [])
    miss_msg = _format_grounded_rag_answer("cancellation policy", "index_missing", [])
    no_ev_msg = _format_grounded_rag_answer("cancellation policy", "no_relevant_information", [])
    assert no_ev_msg == NO_EVIDENCE_MESSAGE
    assert err_msg != NO_EVIDENCE_MESSAGE
    assert miss_msg != NO_EVIDENCE_MESSAGE


def test_supported_policy_questions_return_grounded_citations(monkeypatch: pytest.MonkeyPatch):
    from app.rag.retriever import retrieve_travel_documents

    monkeypatch.setenv("LLM_MODEL", "")
    client = TestClient(api.app)
    thread_id, headers = _new_session(client)
    cases = [
        ("What is the cancellation policy?", "cancellation_refund_policy.md"),
        ("What is your refund policy?", "cancellation_refund_policy.md"),
        ("What are the hotel check-in requirements?", "hotel_policy.md"),
        ("What time is hotel checkout?", "hotel_policy.md"),
        ("Do revised quotations require fresh approval?", "cancellation_refund_policy.md"),
        ("What are the available payment policies?", "payment_procedures.md"),
        ("What are the transportation policies?", "transportation_guidelines.md"),
    ]
    for question, expected_file in cases:
        resp = client.post(
            "/chat",
            json={"thread_id": thread_id, "message": question},
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["retrieval_status"] == "ok", f"Failed for: {question}"
        files = {s.get("source_filename") for s in body["document_sources"]}
        assert expected_file in files, f"Expected {expected_file} in {files} for: {question}"
        assert "Source:" in body["reply"]

    # Also verify date-change policy directly against the retriever (since chat intent
    # treats "change my travel dates" without policy wording as a trip update).
    date_res = retrieve_travel_documents("Can I change my travel dates?", auto_ingest=True)
    assert date_res["retrieval_status"] == "ok"
    assert "cancellation_refund_policy.md" in date_res["source_filenames"]


def test_unsupported_and_supported_policy_questions_preserve_conversation_memory(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_MODEL", "")
    client = TestClient(api.app)
    thread_id, headers = _new_session(client)

    r1 = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Plan a five-day Munnar trip for four adults."},
        headers=headers,
    ).json()
    assert r1["workflow_status"] == "clarification_needed"
    assert r1["known_details"]["destination"] == "Munnar"
    assert r1["known_details"]["adults"] == 4
    assert r1["known_details"]["duration_days"] == 5

    r2 = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "My budget is INR 65000."},
        headers=headers,
    ).json()
    assert r2["workflow_status"] == "clarification_needed"
    assert str(r2["known_details"]["budget"]) == "65000"

    # Unsupported policy question must not overwrite trip state or trigger a quotation
    r3 = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "What is your submarine charter refund policy?"},
        headers=headers,
    ).json()
    assert r3["response_type"] == "policy_answer"
    assert r3["workflow_status"] == "clarification_needed"
    assert r3["retrieval_status"] == "no_relevant_information"
    assert r3["document_sources"] == []
    assert "could not find" in r3["reply"].lower()
    assert r3["known_details"]["destination"] == "Munnar"
    assert r3["known_details"]["adults"] == 4
    assert r3["known_details"]["duration_days"] == 5
    assert str(r3["known_details"]["budget"]) == "65000"

    # Supported policy question must also preserve trip state
    r4 = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "What is the cancellation policy?"},
        headers=headers,
    ).json()
    assert r4["response_type"] == "policy_answer"
    assert r4["workflow_status"] == "clarification_needed"
    assert r4["retrieval_status"] == "ok"
    assert r4["known_details"]["destination"] == "Munnar"
    assert str(r4["known_details"]["budget"]) == "65000"

    # Follow-up preference update continues original workflow with all details intact
    r5 = client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "I prefer a three-star hotel and an AC SUV."},
        headers=headers,
    ).json()
    assert r5["workflow_status"] == "clarification_needed"
    assert r5["known_details"]["destination"] == "Munnar"
    assert r5["known_details"]["adults"] == 4
    assert r5["known_details"]["duration_days"] == 5
    assert str(r5["known_details"]["budget"]) == "65000"
    assert r5["known_details"]["hotel_category"] == "3-Star"
    assert "start_date" in r5["missing_fields"]
