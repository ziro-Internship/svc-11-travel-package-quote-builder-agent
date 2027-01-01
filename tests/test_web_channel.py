"""Automated tests for the web chat interface, static assets, authentication, and security.

Covers:
- Serving customer web chat UI, admin auth gate, and static CSS/JS assets
- Ensuring outputs/ directory is not publicly mounted
- Health check endpoint contract
- Rejecting empty, whitespace-only, and invalid chat inputs
- Session creation, isolation, and CSRF enforcement for cookie sessions
- Admin endpoints failing closed when unconfigured and rejecting invalid tokens
- Safe backend error responses without leaking stack traces
- Frontend static checks preventing innerHTML usage and hardcoded secrets
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["LLM_MODEL"] = ""

from app import api
from app.graph import build_graph
from app.llm import OfflineLLM

api.graph = build_graph(OfflineLLM())
client = TestClient(api.app)

STATIC_DIR = Path(__file__).resolve().parents[1] / "app" / "static"


def test_root_serves_web_chat_interface():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "TravelQuote AI" in resp.text
    assert "Intelligent Travel Package Assistant" in resp.text
    # Customer UI must not contain self-approval buttons or hardcoded admin tokens
    assert "Approve & Send" not in resp.text
    assert "ADMIN_API_TOKEN" not in resp.text


def test_admin_page_serves_auth_gate_without_secrets():
    resp = client.get("/admin")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Staff Sign In" in resp.text
    assert "adminLoginForm" in resp.text


def test_static_css_and_js_assets_served():
    for asset, content_type in (
        ("/static/styles.css", "text/css"),
        ("/static/chat.js", "javascript"),
        ("/static/admin.js", "javascript"),
    ):
        resp = client.get(asset)
        assert resp.status_code == 200, f"Asset {asset} failed with {resp.status_code}"
        assert content_type in resp.headers.get("content-type", "").lower()


def test_outputs_directory_is_not_publicly_mounted():
    resp = client.get("/outputs/DEMO-QTE-001_v1.pdf")
    assert resp.status_code == 404


def test_health_endpoint_contract():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True


def test_empty_and_whitespace_messages_rejected():
    for bad in ("", "   ", "\n\t"):
        resp = client.post("/chat", json={"thread_id": "val-empty", "message": bad})
        assert resp.status_code == 422


def test_invalid_chat_input_rejected():
    # Invalid thread_id format
    resp = client.post("/chat", json={"thread_id": "../bad/thread", "message": "hello"})
    assert resp.status_code == 422
    # Missing required field
    resp = client.post("/chat", json={"thread_id": "val-missing"})
    assert resp.status_code == 422
    # Overly long message
    resp = client.post("/chat", json={"thread_id": "val-long", "message": "a" * 5000})
    assert resp.status_code == 422


def test_session_creation_and_isolation():
    c_a = TestClient(api.app)
    c_b = TestClient(api.app)

    sess_a = c_a.post("/api/sessions")
    assert sess_a.status_code == 200
    data_a = sess_a.json()
    tid_a = data_a["thread_id"]
    csrf_a = data_a["csrf_token"]

    sess_b = c_b.post("/api/sessions")
    assert sess_b.status_code == 200
    data_b = sess_b.json()
    tid_b = data_b["thread_id"]
    csrf_b = data_b["csrf_token"]

    assert tid_a != tid_b

    # Customer A can use own session with CSRF token
    ok_a = c_a.post(
        "/chat",
        headers={"X-CSRF-Token": csrf_a},
        json={"thread_id": tid_a, "message": "What is the cancellation policy?"},
    )
    assert ok_a.status_code == 200

    # Customer B CANNOT read or write Customer A's session
    denied_read = c_b.get(f"/api/sessions/{tid_a}")
    assert denied_read.status_code == 403

    denied_write = c_b.post(
        "/chat",
        headers={"X-CSRF-Token": csrf_b},
        json={"thread_id": tid_a, "message": "Show me Customer A's trip"},
    )
    assert denied_write.status_code == 403


def test_cookie_session_requires_csrf_header():
    c = TestClient(api.app)
    sess = c.post("/api/sessions").json()
    tid = sess["thread_id"]

    # Missing CSRF token on cookie-authenticated POST /chat must be rejected
    resp = c.post("/chat", json={"thread_id": tid, "message": "What is the cancellation policy?"})
    assert resp.status_code == 403

    # Valid CSRF token succeeds
    ok = c.post(
        "/chat",
        headers={"X-CSRF-Token": sess["csrf_token"]},
        json={"thread_id": tid, "message": "What is the cancellation policy?"},
    )
    assert ok.status_code == 200


def test_admin_endpoints_fail_closed_when_unconfigured(monkeypatch):
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    resp = client.get("/api/admin/quotations")
    assert resp.status_code == 503

    login_resp = client.post("/api/admin/login", json={"token": "anything"})
    assert login_resp.status_code == 503


def test_admin_endpoints_reject_wrong_token(monkeypatch):
    monkeypatch.setenv("ADMIN_API_TOKEN", "test-secret-admin-token-123")
    resp = client.get("/api/admin/quotations", headers={"Authorization": "Bearer wrong-token"})
    assert resp.status_code == 401

    resp_missing = client.get("/api/admin/quotations")
    assert resp_missing.status_code == 401

    ok = client.get(
        "/api/admin/quotations",
        headers={"Authorization": "Bearer test-secret-admin-token-123"},
    )
    assert ok.status_code == 200
    assert "quotations" in ok.json()


def test_backend_error_handled_safely_without_stack_trace(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("SECRET_DB_PASSWORD=supersecret traceback leak")

    monkeypatch.setattr(api.graph, "invoke", boom)
    safe_client = TestClient(api.app, raise_server_exceptions=False)
    resp = safe_client.post("/chat", json={"thread_id": "err-test-1", "message": "hello world"})
    assert resp.status_code == 500
    body = resp.text
    assert "supersecret" not in body
    assert "Traceback" not in body
    assert "SECRET_DB_PASSWORD" not in body


def test_frontend_security_no_innerhtml_or_hardcoded_secrets():
    for filename in ("index.html", "chat.js", "admin.html", "admin.js"):
        content = (STATIC_DIR / filename).read_text(encoding="utf-8")
        assert ".innerHTML" not in content, f"{filename} must not use innerHTML"
        assert "outerHTML" not in content, f"{filename} must not use outerHTML"
        assert "document.write(" not in content, f"{filename} must not use document.write"
        assert "localStorage.setItem" not in content, f"{filename} must not store data in localStorage"
        assert "localStorage.getItem" not in content, f"{filename} must not read data from localStorage"
        assert "localStorage[" not in content, f"{filename} must not store data in localStorage"
        assert "sk-proj-" not in content
        assert "gsk_" not in content
