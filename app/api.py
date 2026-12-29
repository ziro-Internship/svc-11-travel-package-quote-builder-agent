"""HTTP API for your agent (Days 9, 12). Run: uvicorn app.api:app --reload

Preserves /health, /chat, and /approve endpoints.
- Travel quotation requests execute via the Day 9 Plan-and-Execute graph.
- Ordinary customer chat messages can never grant human approval.
- Legacy starter demo commands ('find ...', 'send <name>: <text>') continue
  to work via `graph` for backward compatibility with existing API tests.
"""
from __future__ import annotations

import re
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.graph import build_graph, build_travel_graph
from app.guardrails import AUDIT_LOGGER, MAX_MESSAGE_CHARS, MAX_THREAD_ID_CHARS, detect_prompt_injection_signals
from app.nodes import _format_grounded_rag_answer, classify_user_intent
from app.state import create_initial_state
from app.tools.document_search import search_travel_documents_data

load_dotenv()
app = FastAPI(title="Agent API")
graph = build_graph()
travel_graph = build_travel_graph()

_TRAVEL_KEYWORDS_RE = re.compile(
    r"\b(trip|tour|travel|itinerary|quote|quotation|package|hotel|munnar|alleppey|goa|ooty|jaipur|kerala|"
    r"policy|policies|cancel|cancellation|refund|reschedul\w*|check[- ]?in|check[- ]?out|"
    r"inclusion\w*|exclusion\w*|luggage|baggage|payment\s+procedure\w*|deposit|receipt\w*|"
    r"booking\s+procedure\w*|guideline\w*|faq)\b",
    re.I,
)
_ACTIVE_TRAVEL_THREADS: set[str] = set()


class ChatIn(BaseModel):
    thread_id: str = Field(min_length=1, max_length=MAX_THREAD_ID_CHARS)
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ApproveIn(BaseModel):
    """Approval request payload.

    Security limitation: ``approved_by`` is currently a caller-supplied label
    for development/testing and is NOT cryptographically authenticated identity.
    Production deployments must enforce JWT/OAuth/SSO authentication and RBAC.
    """

    thread_id: str = Field(min_length=1, max_length=MAX_THREAD_ID_CHARS)
    approve: bool | None = None
    decision: str | None = None  # "approve" | "revise" | "reject"
    approved_by: str = Field(default="trusted_api_reviewer", min_length=1, max_length=100)
    feedback: str | None = Field(default=None, max_length=2000)


_ALLOWED_APPROVAL_DECISIONS = frozenset({"approve", "revise", "reject"})


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    val = getattr(interrupts[0], "value", interrupts[0])
    return val if isinstance(val, dict) else {"value": val}


def _format_travel_response(result: dict[str, Any]) -> dict[str, Any]:
    intr = _extract_interrupt_payload(result)
    if intr is not None:
        if intr.get("type") == "clarification_required":
            return {
                "reply": intr.get("message", "Please provide the missing travel details."),
                "pending_action": None,
                "workflow_status": "clarification_needed",
                "missing_fields": intr.get("missing_fields", []),
                "interrupt": intr,
            }
        if intr.get("type") == "human_approval_required":
            return {
                "reply": (
                    f"Quotation {intr.get('quote_id')} (v{intr.get('quote_version')}) is ready "
                    "and awaiting trusted human approval before delivery."
                ),
                "pending_action": result.get("pending_action")
                or {
                    "name": intr.get("requested_action", "send_message"),
                    "quote_id": intr.get("quote_id"),
                    "quote_version": intr.get("quote_version"),
                    "recipient_id": intr.get("recipient_id"),
                    "pdf_path": intr.get("pdf_path"),
                },
                "workflow_status": "awaiting_approval",
                "quote_id": intr.get("quote_id"),
                "quote_version": intr.get("quote_version"),
                "pdf_path": intr.get("pdf_path"),
                "interrupt": intr,
            }

    messages = result.get("messages") or []
    reply = result.get("final_response") or (messages[-1].content if messages else "")
    payload: dict[str, Any] = {
        "reply": reply,
        "pending_action": result.get("pending_action"),
        "workflow_status": result.get("workflow_status", "completed"),
        "quote_id": result.get("quote_id"),
        "quote_version": result.get("quote_version"),
        "delivery_status": result.get("delivery_status"),
        "pdf_path": result.get("pdf_path"),
    }
    if result.get("retrieval_status") and result.get("retrieval_status") != "not_run":
        payload["retrieval_status"] = result.get("retrieval_status")
        payload["document_sources"] = list(result.get("document_sources") or [])
    return payload


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat")
def chat(body: ChatIn):
    config = {"configurable": {"thread_id": body.thread_id}}

    # Continue an active travel workflow if paused for clarification or awaiting approval
    if body.thread_id in _ACTIVE_TRAVEL_THREADS:
        snapshot = travel_graph.get_state(config)
        next_nodes = tuple(getattr(snapshot, "next", ()) or ())
        if "clarification_node" in next_nodes:
            out = travel_graph.invoke(Command(resume=body.message), config)
            return _format_travel_response(out)
        if "human_approval_node" in next_nodes:
            # Allow read-only policy Q&A without resetting pending approval or granting approval.
            if classify_user_intent(body.message, snapshot.values.get("trip_request")) == "policy_query":
                rag_res = search_travel_documents_data(body.message)
                answer = _format_grounded_rag_answer(
                    body.message,
                    rag_res["retrieval_status"],
                    rag_res["results"],
                )
                return {
                    "reply": answer,
                    "pending_action": snapshot.values.get("pending_action"),
                    "workflow_status": "awaiting_approval",
                    "quote_id": snapshot.values.get("quote_id"),
                    "quote_version": snapshot.values.get("quote_version"),
                    "retrieval_status": rag_res["retrieval_status"],
                    "document_sources": [
                        {
                            "source_filename": r.get("source_filename"),
                            "section": r.get("section"),
                            "chunk_id": r.get("chunk_id"),
                            "score": r.get("score"),
                        }
                        for r in rag_res.get("results") or []
                    ],
                }
            # Security rule: ordinary customer chat messages cannot grant approval.
            AUDIT_LOGGER.record(
                "unauthorized_action_blocked",
                "blocked",
                "CHAT_APPROVAL_ATTEMPT",
                thread_id=body.thread_id,
                quote_id=snapshot.values.get("quote_id"),
                quote_version=snapshot.values.get("quote_version"),
                details={"injection_signals": detect_prompt_injection_signals(body.message)},
            )
            return {
                "reply": (
                    "This quotation is awaiting trusted human approval via the /approve endpoint. "
                    "Customer chat messages cannot approve or trigger quotation delivery."
                ),
                "pending_action": snapshot.values.get("pending_action"),
                "workflow_status": "awaiting_approval",
                "quote_id": snapshot.values.get("quote_id"),
                "quote_version": snapshot.values.get("quote_version"),
            }

    # Route new travel enquiries and policy questions through the Day 11 graph
    if _TRAVEL_KEYWORDS_RE.search(body.message):
        _ACTIVE_TRAVEL_THREADS.add(body.thread_id)
        snapshot = travel_graph.get_state(config)
        if getattr(snapshot, "values", None):
            # Existing thread: preserve checkpointed state and append only the new message
            out = travel_graph.invoke({"messages": [HumanMessage(content=body.message)]}, config)
        else:
            init_state = create_initial_state(body.message)
            init_state["thread_id"] = body.thread_id
            out = travel_graph.invoke(init_state, config)
        return _format_travel_response(out)

    # Starter compatibility path for existing demo commands and tests
    out = graph.invoke({"messages": [HumanMessage(content=body.message)]}, config)
    return {"reply": out["messages"][-1].content, "pending_action": out.get("pending_action")}


@app.post("/approve")
def approve(body: ApproveIn):
    config = {"configurable": {"thread_id": body.thread_id}}

    # Resolve decision string cleanly from either `decision` or `approve` bool
    if body.decision is not None:
        decision = body.decision.strip().lower()
        if decision not in _ALLOWED_APPROVAL_DECISIONS:
            AUDIT_LOGGER.record(
                "input_validation_failed",
                "blocked",
                "INVALID_APPROVAL_DECISION",
                thread_id=body.thread_id,
                actor=body.approved_by,
            )
            raise HTTPException(
                status_code=400,
                detail=f"Invalid decision '{body.decision}'. Expected one of: approve, revise, reject.",
            )
    elif body.approve is True:
        decision = "approve"
    else:
        decision = "reject"

    if body.thread_id in _ACTIVE_TRAVEL_THREADS:
        snapshot = travel_graph.get_state(config)
        next_nodes = tuple(getattr(snapshot, "next", ()) or ())
        if "human_approval_node" in next_nodes:
            out = travel_graph.invoke(
                Command(
                    resume={
                        "decision": decision,
                        "approved_by": body.approved_by,
                        "feedback": body.feedback or "",
                    }
                ),
                config,
            )
            return _format_travel_response(out)

    # Starter compatibility path
    if decision != "approve":
        graph.update_state(config, {"pending_action": None})
        return {"reply": "Okay, I won't do that.", "pending_action": None}
    # Run the waiting tool call, then let the agent answer.
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, config)
    return {"reply": out["messages"][-1].content, "pending_action": out.get("pending_action")}
