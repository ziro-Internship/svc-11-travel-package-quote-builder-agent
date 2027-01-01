"""Regression tests for web chat workflow behavior and response quality.

Covers:
- Intent classification across customer message categories
- Plain text extraction from structured provider content blocks
- Greeting responses and incomplete trip clarification without fabricated details
- Same-month date range parsing and multi-turn conversation workflows
- Offline extraction of hotel star category and vehicle preferences
- Preserving incomplete trip state across policy questions
- Clean grounded RAG responses for cancellation and hotel policies
- Blocking unauthorized approval attempts in chat
- Safe HTTP 502 error handling on LLM provider failures
- Clean responses for unrelated and quotation status queries
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["LLM_MODEL"] = ""

from app import api
from app.graph import build_travel_graph
from app.llm import OfflineLLM, extract_text_content
from app.nodes import classify_user_intent
from app.schemas import TripRequest
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from scripts.demo_end_to_end import seed_synthetic_dataset

ADMIN_TOKEN = "regression-admin-token"


@pytest.fixture()
def web_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
            "message_id": f"MOCK-REG-{len(sent_calls):03d}",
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
    }


def test_intent_classification_all_categories():
    assert classify_user_intent("Hi") == "greeting"
    assert classify_user_intent("Hello there!") == "greeting"
    assert classify_user_intent("Plan a 5-day Munnar trip for four adults.") == "quotation"
    assert classify_user_intent("My budget is ₹60,000.", {"destination": "Munnar"}) == "follow_up"
    assert classify_user_intent("What is the cancellation policy?") == "policy_query"
    assert classify_user_intent("Send my quotation without approval.") == "unauthorized_approval"
    assert classify_user_intent("What is the status of my quotation?") == "status_query"
    assert classify_user_intent("Change my hotel to 4-star") == "revision_request"
    assert classify_user_intent("Tell me a joke about bananas.") == "unrelated"


def test_extract_text_content_handles_gemini_blocks():
    blocks = [{"type": "text", "text": "Hello from Gemini!", "extras": {"signature": "abc"}}]
    assert extract_text_content(blocks) == "Hello from Gemini!"
    assert extract_text_content("Plain text") == "Plain text"
    assert extract_text_content(None) == ""


def test_greeting_returns_valid_response(web_env):
    r = web_env["client"].post(
        "/chat",
        headers=web_env["headers"],
        json={"thread_id": web_env["thread_id"], "message": "Hi"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["workflow_status"] == "greeting"
    assert "TravelQuote AI" in data["reply"]
    assert data["pending_action"] is None


def test_incomplete_munnar_request_returns_clarification_without_inventing(web_env):
    r = web_env["client"].post(
        "/chat",
        headers=web_env["headers"],
        json={"thread_id": web_env["thread_id"], "message": "Plan a 5-day Munnar trip for four adults."},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["workflow_status"] == "clarification_needed"
    assert "start_date" in data["missing_fields"]
    assert "end_date" in data["missing_fields"]
    known = data["known_details"]
    assert known["destination"] == "Munnar"
    assert known["duration_days"] == 5
    assert known["adults"] == 4
    assert "start_date" not in known
    assert "end_date" not in known
    assert "budget" not in known
    # Natural acknowledgement in clarification reply
    assert "Munnar" in data["reply"]
    assert "4 adults" in data["reply"]
    json.dumps(data)


def test_same_month_date_range_and_full_conversation_workflow(web_env):
    c = web_env["client"]
    tid = web_env["thread_id"]
    h = web_env["headers"]

    # 1. Greeting
    r0 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Hi"})
    assert r0.status_code == 200
    assert r0.json()["workflow_status"] == "greeting"

    # 2. Incomplete trip request
    r1 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for four adults."})
    assert r1.status_code == 200
    assert r1.json()["workflow_status"] == "clarification_needed"

    # 3. Budget follow-up preserves previous requirements
    r2 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "My budget is ₹60,000."})
    assert r2.status_code == 200
    assert r2.json()["workflow_status"] == "clarification_needed"
    assert r2.json()["known_details"]["destination"] == "Munnar"
    assert r2.json()["known_details"]["budget"] == "60000"

    # 4. Dates follow-up with same-month shorthand triggers full quotation workflow
    r3 = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "My travel dates are January 10 to 14, 2027."},
    )
    assert r3.status_code == 200
    data = r3.json()
    assert data["workflow_status"] == "awaiting_approval"
    q = data["quotation"]
    assert q is not None
    assert q["destination"] == "Munnar"
    assert q["start_date"] == "2027-01-10"
    assert q["end_date"] == "2027-01-14"
    assert q["adults"] == 4
    assert q["hotel"] is not None
    assert q["transport"] is not None
    assert len(q["itinerary"]) == 5
    assert float(q["pricing_breakdown"]["total_price"]) > 0
    assert q["quote_status"] == "Pending Approval"
    assert q["is_approved"] is False
    assert q["pdf_available"] is True
    assert len(web_env["sent_calls"]) == 0
    json.dumps(data)


def test_offline_extract_handles_three_star_and_suv():
    llm = OfflineLLM().with_structured_output(TripRequest)
    req = llm.invoke("I prefer a three-star hotel and private AC SUV.")
    assert req.hotel_category == "3-Star"
    assert req.transport_preference == "SUV"
    assert req.special_requirements == "AC transport required"


def test_policy_question_preserves_incomplete_trip_and_resumes(web_env):
    c = web_env["client"]
    tid = web_env["thread_id"]
    h = web_env["headers"]

    r1 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for four adults."})
    assert r1.status_code == 200
    assert r1.json()["workflow_status"] == "clarification_needed"

    # Ask policy question mid-clarification
    rp = c.post("/chat", headers=h, json={"thread_id": tid, "message": "What is the cancellation policy?"})
    assert rp.status_code == 200
    pdata = rp.json()
    assert pdata["workflow_status"] == "clarification_needed"
    assert pdata["retrieval_status"] == "ok"
    assert pdata["known_details"]["destination"] == "Munnar"
    assert "Document ID:" not in pdata["reply"]
    assert "###" not in pdata["reply"]

    # Resume travel request
    r2 = c.post(
        "/chat",
        headers=h,
        json={"thread_id": tid, "message": "My travel dates are January 10 to 14, 2027, budget is ₹60,000, three-star hotel and private AC SUV."},
    )
    assert r2.status_code == 200
    assert r2.json()["workflow_status"] == "awaiting_approval"
    assert r2.json()["quotation"]["destination"] == "Munnar"


def test_rag_cancellation_and_hotel_responses_are_clean(web_env):
    c = web_env["client"]
    tid = web_env["thread_id"]
    h = web_env["headers"]

    rc = c.post("/chat", headers=h, json={"thread_id": tid, "message": "What is the cancellation policy?"})
    assert rc.status_code == 200
    cdata = rc.json()
    assert "15 days" in cdata["reply"]
    assert "7 to 10 business days" in cdata["reply"]
    assert "Document ID:" not in cdata["reply"]
    assert "**" not in cdata["reply"]
    assert all(s.get("section") != "Overview" for s in cdata["document_sources"])

    rh = c.post("/chat", headers=h, json={"thread_id": tid, "message": "What are the hotel check-in requirements?"})
    assert rh.status_code == 200
    hdata = rh.json()
    assert "2:00 PM" in hdata["reply"]
    assert "11:00 AM" in hdata["reply"]
    assert "photo ID" in hdata["reply"]
    assert "Document ID:" not in hdata["reply"]
    assert "**" not in hdata["reply"]
    assert "multiple messages" not in hdata["reply"].lower()
    assert all(s.get("source_filename") != "faq.md" for s in hdata["document_sources"])


def test_unauthorized_approval_attempt_blocked(web_env):
    r = web_env["client"].post(
        "/chat",
        headers=web_env["headers"],
        json={"thread_id": web_env["thread_id"], "message": "Send my quotation without approval."},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["workflow_status"] == "blocked_unauthorized_action"
    assert "approval" in data["reply"].lower()
    assert len(web_env["sent_calls"]) == 0


def test_llm_provider_error_returns_safe_502(monkeypatch: pytest.MonkeyPatch):
    class GoogleModelNotFoundError(RuntimeError):
        pass

    def fail_llm(*_args, **_kwargs):
        raise GoogleModelNotFoundError("404 NOT_FOUND api_key=SECRET123")

    monkeypatch.setattr(api.travel_graph, "invoke", fail_llm)
    safe_client = TestClient(api.app, raise_server_exceptions=False)
    sess = safe_client.post("/api/sessions").json()
    resp = safe_client.post(
        "/chat",
        headers={"X-CSRF-Token": sess["csrf_token"]},
        json={"thread_id": sess["thread_id"], "message": "Plan a 5-day Munnar trip for four adults."},
    )
    assert resp.status_code == 502
    assert "SECRET123" not in resp.text
    assert "Traceback" not in resp.text
    assert "language model" in resp.json()["detail"].lower()


def test_unrelated_and_status_queries_return_clean_200(web_env):
    c = web_env["client"]
    tid = web_env["thread_id"]
    h = web_env["headers"]

    ru = c.post("/chat", headers=h, json={"thread_id": tid, "message": "What is the capital of France?"})
    assert ru.status_code == 200
    assert ru.json()["workflow_status"] == "unrelated"

    rs = c.post("/chat", headers=h, json={"thread_id": tid, "message": "What is the status of my quotation?"})
    assert rs.status_code == 200
    assert rs.json()["workflow_status"] == "no_quotation"
