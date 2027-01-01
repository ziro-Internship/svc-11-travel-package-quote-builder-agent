"""Day 12 Web Chat Channel live demonstration script.

Runs actual requests against the FastAPI application (`app.api`) using
TestClient, OfflineLLM, synthetic travel data, mock messaging, and a temporary
ADMIN_API_TOKEN. No real credentials, WhatsApp messages, or payments are used.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

os.environ["LLM_MODEL"] = ""
os.environ["ADMIN_API_TOKEN"] = "demo-local-admin-token"

from app import api
from app.graph import build_travel_graph
from app.llm import OfflineLLM
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from scripts.demo_end_to_end import seed_synthetic_dataset


def _step(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = root / "data"
        out_dir = root / "outputs"
        data_dir.mkdir()
        out_dir.mkdir()
        seed_synthetic_dataset(data_dir)

        approvals = ApprovalRegistry()
        deliveries = DeliveryStore()
        api.travel_graph = build_travel_graph(
            llm=OfflineLLM(),
            data_dir=data_dir,
            output_dir=out_dir,
            approval_registry=approvals,
            delivery_store=deliveries,
        )
        api.OUTPUT_DIR = out_dir
        api.APPROVAL_REGISTRY = approvals

        customer = TestClient(api.app)
        staff = TestClient(api.app)
        admin_headers = {"Authorization": f"Bearer {os.environ['ADMIN_API_TOKEN']}"}

        _step("1. Health check & Web Chat UI")
        print("GET /health ->", customer.get("/health").json())
        print("GET / status ->", customer.get("/").status_code)

        _step("2. Create customer session")
        sess = customer.post("/api/sessions").json()
        tid = sess["thread_id"]
        csrf_headers = {"X-CSRF-Token": sess["csrf_token"]}
        print("Session thread_id:", tid)

        _step("3. Submit initial travel requirements")
        r1 = customer.post(
            "/chat",
            headers=csrf_headers,
            json={"thread_id": tid, "message": "Plan a 5-day Munnar trip for four adults."},
        ).json()
        print("Status:", r1["workflow_status"])
        print("Reply:", r1["reply"])

        _step("4. Follow-up #1 (Budget)")
        r2 = customer.post(
            "/chat",
            headers=csrf_headers,
            json={"thread_id": tid, "message": "My budget is INR 60000."},
        ).json()
        print("Status:", r2["workflow_status"])
        print("Reply:", r2["reply"])

        _step("5. Policy question (RAG)")
        rp = customer.post(
            "/chat",
            headers=csrf_headers,
            json={"thread_id": tid, "message": "What is the cancellation policy?"},
        ).json()
        print("Reply preview:", (rp["reply"] or "")[:220])
        print("Sources:", [s.get("source_filename") for s in (rp.get("document_sources") or [])])

        _step("6. Restart flow in fresh session & generate quotation")
        sess2 = customer.post("/api/sessions").json()
        tid2 = sess2["thread_id"]
        h2 = {"X-CSRF-Token": sess2["csrf_token"]}
        customer.post("/chat", headers=h2, json={"thread_id": tid2, "message": "Plan a 5-day Munnar trip for four adults."})
        customer.post("/chat", headers=h2, json={"thread_id": tid2, "message": "My budget is INR 60000."})
        q_resp = customer.post(
            "/chat",
            headers=h2,
            json={"thread_id": tid2, "message": "From 2027-01-10 to 2027-01-14, 3-star hotel and AC SUV."},
        ).json()
        q = q_resp["quotation"]
        print("Quote:", q["quote_id"], f"v{q['quote_version']}")
        print("Workflow status:", q_resp["workflow_status"])
        print("Total (INR):", q["pricing_breakdown"]["total_price"])

        _step("7. Unauthorized approval & unapproved PDF blocked")
        unauth = customer.post("/approve", json={"thread_id": tid2, "decision": "approve"})
        print("Unauthorized /approve HTTP:", unauth.status_code)
        draft_pdf = customer.get(f"/api/quotes/{q['quote_id']}/pdf?version={q['quote_version']}")
        print("Customer unapproved PDF HTTP:", draft_pdf.status_code)

        _step("8. Authorized staff approval")
        approved = staff.post(
            "/approve",
            headers=admin_headers,
            json={"thread_id": tid2, "decision": "approve", "approved_by": "Agency Demo Manager"},
        ).json()
        print("Delivery status:", approved["delivery_status"])
        print("Reply:", approved["reply"])

        _step("9. Customer downloads approved PDF")
        ok_pdf = customer.get(f"/api/quotes/{q['quote_id']}/pdf?version={q['quote_version']}")
        print("Approved PDF HTTP:", ok_pdf.status_code, "| Content-Type:", ok_pdf.headers.get("content-type"))
        print("Approved PDF bytes:", len(ok_pdf.content))


if __name__ == "__main__":
    main()
