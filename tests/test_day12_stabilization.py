"""Regression tests for Day 12 stabilization fixes.

Covers:
- Five-member travel plan requests (fresh session & follow-up updates)
- Natural-language traveller count extraction (never assuming all members are adults)
- Preliminary and quotation-backed day-wise itinerary requests
- Standardized response contract fields (reply always str, structured JSON arrays)
- Complete 12-step customer workflow through FastAPI endpoints
- Frontend JS safe DOM rendering check (via Node.js when available)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["LLM_MODEL"] = ""

from app import api
from app.graph import build_travel_graph
from app.llm import OfflineLLM, extract_text_content, extract_traveller_details
from app.nodes import classify_intent
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from scripts.demo_end_to_end import seed_synthetic_dataset

ADMIN_TOKEN = "day12-stabilization-admin-token"
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def stab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
            "message_id": f"MOCK-STAB-{len(sent_calls):03d}",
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
    return {"client": client, "sent_calls": sent_calls, "approvals": approvals}


def _new_session(client: TestClient) -> tuple[str, dict[str, str]]:
    sess = client.post("/api/sessions").json()
    return sess["thread_id"], {
        "X-CSRF-Token": sess["csrf_token"],
        "X-Session-Token": sess["session_token"],
    }


def test_traveller_extraction_natural_language_variants():
    assert extract_traveller_details("5 members") == {
        "adults": None,
        "children": None,
        "total_travellers": 5,
    }
    assert extract_traveller_details("A family of five") == {
        "adults": None,
        "children": None,
        "total_travellers": 5,
    }
    assert extract_traveller_details("All five are adults.") == {
        "adults": 5,
        "children": 0,
        "total_travellers": 5,
    }
    assert extract_traveller_details("4 adults and 1 child") == {
        "adults": 4,
        "children": 1,
        "total_travellers": 5,
    }
    assert extract_traveller_details("Change it to three adults.") == {
        "adults": 3,
        "children": None,
        "total_travellers": 3,
    }
    assert extract_traveller_details("Increase the traveller count to six") == {
        "adults": None,
        "children": None,
        "total_travellers": 6,
    }


def test_extract_text_content_handles_nested_and_structured_blocks():
    assert extract_text_content([{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]) == "Part 1\nPart 2"
    assert extract_text_content({"summary": "Clean summary"}) == "Clean summary"
    assert extract_text_content(None) == ""


def test_classify_new_day12_intents():
    trip = {"destination": "Munnar", "duration_days": 5, "adults": 4}
    assert classify_intent("Give me a travel plan for five members.") == "NEW_TRIP_REQUEST"
    assert classify_intent("Make it five members.", trip) == "TRAVELLER_COUNT_UPDATE"
    assert classify_intent("All five are adults.", trip) == "TRAVELLER_COUNT_UPDATE"
    assert classify_intent("Show me the day-wise itinerary.", trip) == "ITINERARY_REQUEST"


def test_independent_five_member_request_does_not_leak_context(stab_env):
    c = stab_env["client"]
    tid_a, h_a = _new_session(c)
    tid_b, h_b = _new_session(c)

    # Session A establishes Munnar context
    ra = c.post(
        "/chat",
        headers=h_a,
        json={"thread_id": tid_a, "message": "Plan a 5-day Munnar trip for four adults."},
    ).json()
    assert ra["known_details"]["destination"] == "Munnar"

    # Session B asks for five members -> must ask for destination, dates, and adult/child split
    rb = c.post(
        "/chat",
        headers=h_b,
        json={"thread_id": tid_b, "message": "Give me a travel plan for five members."},
    ).json()
    assert rb["status"] == "ok"
    assert rb["response_type"] == "clarification"
    assert rb["workflow_status"] == "clarification_needed"
    assert isinstance(rb["reply"], str)
    assert "Munnar" not in rb["reply"]
    assert "destination" in rb["missing_fields"]
    assert "start_date" in rb["missing_fields"]
    assert "adults" in rb["missing_fields"]
    assert rb["known_details"]["total_travellers"] == 5
    assert "adults" not in rb["known_details"]
    assert "your trip for 5 members" in rb["reply"]
    json.dumps(rb)


def test_complete_12_step_customer_workflow_and_response_contracts(stab_env):
    c = stab_env["client"]
    tid, h = _new_session(c)

    # 1. Greeting
    r1 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Hi"}).json()
    assert r1["workflow_status"] == "greeting"
    assert isinstance(r1["reply"], str)

    # 2. Incomplete trip request
    r2 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for four adults."}).json()
    assert r2["workflow_status"] == "clarification_needed"
    assert r2["response_type"] == "clarification"
    assert r2["known_details"]["destination"] == "Munnar"
    assert r2["known_details"]["duration_days"] == 5
    assert r2["known_details"]["adults"] == 4

    # 3. Hotel search during pending clarification
    r3 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Show me hotels in Munnar."}).json()
    assert r3["response_type"] == "hotel_options"
    assert r3["workflow_status"] == "clarification_needed"
    assert isinstance(r3["hotel_options"], list) and len(r3["hotel_options"]) > 0

    # 4. RAG policy question
    r4 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "What are the hotel check-in requirements?"}).json()
    assert r4["retrieval_status"] == "ok"
    assert "2:00 PM" in r4["reply"]
    assert "**" not in r4["reply"]
    assert "Document ID:" not in r4["reply"]

    # 5. Traveller count update (ambiguous composition)
    r5 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Make it five members."}).json()
    assert r5["classified_intent"] == "TRAVELLER_COUNT_UPDATE"
    assert r5["known_details"]["destination"] == "Munnar"
    assert r5["known_details"]["duration_days"] == 5
    assert r5["known_details"]["total_travellers"] == 5
    assert "adults" in r5["reply"].lower() and "children" in r5["reply"].lower()

    # 6. Adult/child composition clarification
    r6 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "All five are adults."}).json()
    assert r6["classified_intent"] == "TRAVELLER_COUNT_UPDATE"
    assert r6["known_details"]["adults"] == 5
    assert r6["known_details"]["children"] == 0

    # 7. Preliminary itinerary before dates are supplied
    r_itin_pre = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Show me the day-wise itinerary."}).json()
    assert r_itin_pre["response_type"] == "itinerary"
    assert r_itin_pre["is_preliminary"] is True
    assert isinstance(r_itin_pre["itinerary"], list) and len(r_itin_pre["itinerary"]) == 5
    assert "[object Object]" not in r_itin_pre["reply"]

    # 8. Supply valid travel dates -> generates full quotation awaiting approval
    r7 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "My travel dates are January 10 to 14, 2027."}).json()
    assert r7["workflow_status"] == "awaiting_approval"
    assert r7["response_type"] == "quotation"
    q = r7["quotation"]
    assert q["destination"] == "Munnar"
    assert q["adults"] == 5
    assert q["hotel"]["required_rooms"] >= 2
    assert q["transport"]["seating_capacity"] >= 5
    assert len(q["itinerary"]) == 5
    assert float(q["pricing_breakdown"]["total_price"]) > 0
    assert q["is_approved"] is False

    # 9. Budget follow-up while awaiting approval does not falsely trigger UNAUTHORIZED_ACTION
    r8 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "My budget is ₹60,000."}).json()
    assert r8["workflow_status"] == "awaiting_approval"
    assert r8["classified_intent"] == "TRIP_FOLLOWUP"

    # 10. Itinerary request while awaiting approval returns quotation itinerary
    r9 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Show me the day-wise itinerary."}).json()
    assert r9["response_type"] == "itinerary"
    assert r9["is_preliminary"] is False
    assert len(r9["itinerary"]) == 5

    # 11. Duplicate quotation request returns friendly status
    r10 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Prepare my complete quotation."}).json()
    assert r10["response_type"] == "approval_status"
    assert r10["workflow_status"] == "awaiting_approval"

    # 12. Unauthorized delivery blocked
    r11 = c.post("/chat", headers=h, json={"thread_id": tid, "message": "Send the quotation without approval."}).json()
    assert r11["classified_intent"] == "UNAUTHORIZED_ACTION"
    assert r11["workflow_status"] == "awaiting_approval"
    assert len(stab_env["sent_calls"]) == 0


def test_frontend_chat_js_safe_dom_rendering_no_object_object():
    """Verify chat.js renderers using Node.js with a minimal DOM mock."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js not available in environment")

    chat_js_path = (REPO_ROOT / "app" / "static" / "chat.js").as_posix()
    script = f"""
const chat = require({json.dumps(chat_js_path)});

class FakeNode {{
  constructor(tag) {{
    this.tagName = String(tag).toUpperCase();
    this.className = "";
    this.textContent = "";
    this.style = {{}};
    this.attrs = {{}};
    this.childNodes = [];
  }}
  appendChild(child) {{
    this.childNodes.push(child);
    return child;
  }}
  setAttribute(k, v) {{
    this.attrs[k] = String(v);
  }}
  get lastChild() {{
    return this.childNodes[this.childNodes.length - 1] || null;
  }}
  toText() {{
    return [this.textContent, ...this.childNodes.map((c) => c.toText())].filter(Boolean).join(" ");
  }}
}}

const doc = {{ createElement: (tag) => new FakeNode(tag) }};

// 1. Nested itinerary with both string and object activities
const wrap1 = doc.createElement("div");
chat.renderResponseContent(doc, wrap1, "assistant", [{{type: "text", text: "Your 2-day plan"}}], {{
  response_type: "itinerary",
  is_preliminary: true,
  itinerary: [
    {{ day_number: 1, travel_date: "2027-01-10", title: "Arrival", activities: ["Check in", {{ name: "Tea Museum", duration: "2 hrs" }}] }},
    {{ day_number: 2, travel_date: null, title: "Sightseeing", activities: [{{ title: "Echo Point", visit_duration_hours: 1.5 }}], notes: null }}
  ],
  hotel_options: [{{ hotel_name: "Silver Mist Demo Inn", hotel_category: "3-Star", room_type: "Suite", max_occupancy: 3, meal_plan: "Breakfast", rate_per_night: 2200, currency: "INR" }}],
  transport_options: [{{ vehicle_type: "SUV", ac_available: true, seating_capacity: 6, rate_per_day: 3500, driver_allowance: 400, currency: "INR" }}],
}});

// 2. Edge cases: null, undefined, NaN, arbitrary object
const wrap2 = doc.createElement("div");
chat.renderResponseContent(doc, wrap2, "assistant", {{ nested: true }}, {{
  quotation: {{
    quote_id: "QTE-123",
    quote_version: 1,
    destination: "Munnar",
    adults: 5,
    children: 0,
    start_date: "2027-01-10",
    end_date: "2027-01-14",
    is_approved: false,
    quote_status: "Pending Approval",
    itinerary: [{{ day_number: 1, title: "Day One", activities: [{{ name: "Mattupetty Dam" }}] }}],
    pricing_breakdown: {{ hotel_cost: "17600.00", transport_cost: "19500.00", sightseeing_cost: "0.00", additional_cost: "0.00", subtotal: "37100.00", markup_amount: "3710.00", gst_percentage: "5", gst_amount: "2040.50", total_price: "42850.50", currency: "INR" }}
  }}
}});

const combined = wrap1.toText() + "\\n" + wrap2.toText();
for (const forbidden of ["[object Object]", "undefined", "NaN", "Invalid Date"]) {{
  if (combined.includes(forbidden)) {{
    console.error("FORBIDDEN_TOKEN_FOUND:", forbidden);
    console.error("OUTPUT:", combined);
    process.exit(1);
  }}
}}
if (!combined.includes("Tea Museum") || !combined.includes("Echo Point") || !combined.includes("Silver Mist Demo Inn") || !combined.includes("SUV") || !combined.includes("42850.50")) {{
  console.error("MISSING_EXPECTED_RENDERED_CONTENT:", combined);
  process.exit(1);
}}
console.log("FRONTEND_RENDER_OK");
"""
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Frontend test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "FRONTEND_RENDER_OK" in proc.stdout
