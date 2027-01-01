"""The agent's state: everything the LangGraph workflow remembers (Day 9).

Preserves compatibility with starter fields (`messages`, `pending_action`,
`approved`) while extending state for the full Plan-and-Execute travel
package quotation workflow.

All values are plain JSON/msgpack-serializable primitives, dicts, lists, or
LangChain BaseMessage instances so they checkpoint cleanly with MemorySaver.

Security rule:
Fields in ``TRUSTED_APPROVAL_FIELDS`` (approval flags, approver identity,
approved version, delivery status) must NEVER be populated from untrusted
LLM outputs or ordinary customer chat messages.
"""
from __future__ import annotations

import uuid
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_EXECUTION_STEPS = 12
DEFAULT_PRICING_RULE_ID = "PR001"

# Fields that only trusted application code may update (never untrusted LLM output).
TRUSTED_APPROVAL_FIELDS: frozenset[str] = frozenset(
    {
        "approved",
        "approval_status",
        "approved_by",
        "approved_at",
        "approved_version",
        "approval_verified",
        "delivery_status",
        "delivery_reference",
        "delivery_result",
        "payment_approved",
        "payment_status",
        "payment_reference",
        "action_id",
    }
)


class AgentState(TypedDict, total=False):
    # --- Conversation ---
    # Chat history. add_messages appends new messages instead of replacing the list.
    messages: Annotated[list[BaseMessage], add_messages]
    request_id: str
    raw_request: str
    recipient_id: str
    request_intent: str  # legacy routing intent string
    classified_intent: str  # Day 12 canonical uppercase intent name

    # --- RAG document retrieval (JSON-serializable, bounded per turn) ---
    retrieval_query: str | None
    retrieved_documents: list[dict[str, Any]]
    retrieved_context: str | None
    document_sources: list[dict[str, Any]]
    retrieval_status: str

    # --- Customer requirements ---
    trip_request: dict[str, Any]
    destination_id: str | None
    missing_fields: list[str]
    clarification_question: str | None

    # --- Planning & execution tracking ---
    plan: list[dict[str, Any]]
    current_step: int
    completed_steps: list[str]
    execution_steps_taken: int
    max_execution_steps: int

    # --- Retrieved catalog information ---
    hotel_options: list[dict[str, Any]]
    transport_options: list[dict[str, Any]]
    sightseeing_options: list[dict[str, Any]]
    tool_results_valid: bool

    # --- Selected options ---
    selected_hotel: dict[str, Any] | None
    selected_transport: dict[str, Any] | None
    relax_preferences: bool
    pricing_rule_id: str

    # --- Itinerary & deterministic pricing ---
    itinerary: list[dict[str, Any]]
    pricing_breakdown: dict[str, Any] | None
    budget_exceeded: bool
    budget_status: str
    budget_summary: dict[str, Any] | None

    # --- Quotation metadata ---
    quote_id: str
    quote_version: int
    quote_status: str
    pdf_path: str | None

    # --- Human-in-the-loop approval (trusted application state only) ---
    # A risky action waiting for a human "yes" (Day 11), e.g. sending a message or a payment.
    pending_action: dict[str, Any] | None
    # Set to True by trusted application code (human reviewer / channel) only.
    approved: bool
    approval_status: str
    approved_by: str | None
    approved_at: str | None
    approved_version: int | None
    approval_verified: bool
    revision_feedback: str | None

    # --- Delivery ---
    delivery_status: str
    delivery_reference: str | None
    delivery_result: dict[str, Any] | None

    # --- Guardrails & Payment metadata (trusted application state only) ---
    thread_id: str | None
    action_id: str | None
    payment_approved: bool
    payment_status: str
    payment_reference: str | None
    output_validated: bool
    guardrail_issues: list[str]

    # --- Workflow control & diagnostics ---
    workflow_status: str
    final_response: str | None
    retry_count: int
    max_retries: int
    errors: list[str]
    last_error: str | None


def sanitize_llm_state_update(update: dict[str, Any]) -> dict[str, Any]:
    """Strip trusted approval and delivery fields from untrusted LLM state updates."""
    return {k: v for k, v in update.items() if k not in TRUSTED_APPROVAL_FIELDS}


def create_initial_state(
    user_message: str | None = None,
    *,
    request_id: str | None = None,
    quote_id: str | None = None,
    recipient_id: str = "SYNTHETIC_RECIPIENT_001",
    pricing_rule_id: str = DEFAULT_PRICING_RULE_ID,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_execution_steps: int = DEFAULT_MAX_EXECUTION_STEPS,
    messages: list[BaseMessage] | None = None,
) -> AgentState:
    """Create a consistently initialized, checkpoint-serializable AgentState."""
    req_id = request_id or f"REQ-{uuid.uuid4().hex[:8].upper()}"
    q_id = quote_id or f"QTE-{req_id.replace('REQ-', '')}"

    initial_messages: list[BaseMessage] = list(messages) if messages else []
    raw_text = ""
    if user_message is not None:
        raw_text = user_message.strip()
        initial_messages.append(HumanMessage(content=user_message))
    elif initial_messages:
        for msg in reversed(initial_messages):
            if isinstance(msg, HumanMessage):
                raw_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

    return {
        "messages": initial_messages,
        "request_id": req_id,
        "raw_request": raw_text,
        "recipient_id": recipient_id,
        "request_intent": "quotation",
        "classified_intent": "NEW_TRIP_REQUEST",
        "retrieval_query": None,
        "retrieved_documents": [],
        "retrieved_context": None,
        "document_sources": [],
        "retrieval_status": "not_run",
        "trip_request": {},
        "destination_id": None,
        "missing_fields": [],
        "clarification_question": None,
        "plan": [],
        "current_step": 0,
        "completed_steps": [],
        "execution_steps_taken": 0,
        "max_execution_steps": max_execution_steps,
        "hotel_options": [],
        "transport_options": [],
        "sightseeing_options": [],
        "tool_results_valid": False,
        "selected_hotel": None,
        "selected_transport": None,
        "relax_preferences": False,
        "pricing_rule_id": pricing_rule_id,
        "itinerary": [],
        "pricing_breakdown": None,
        "budget_exceeded": False,
        "budget_status": "unchecked",
        "budget_summary": None,
        "quote_id": q_id,
        "quote_version": 1,
        "quote_status": "Draft",
        "pdf_path": None,
        "pending_action": None,
        "approved": False,
        "approval_status": "pending",
        "approved_by": None,
        "approved_at": None,
        "approved_version": None,
        "approval_verified": False,
        "revision_feedback": None,
        "delivery_status": "not_sent",
        "delivery_reference": None,
        "delivery_result": None,
        "thread_id": None,
        "action_id": None,
        "payment_approved": False,
        "payment_status": "not_created",
        "payment_reference": None,
        "output_validated": False,
        "guardrail_issues": [],
        "workflow_status": "started",
        "final_response": None,
        "retry_count": 0,
        "max_retries": max_retries,
        "errors": [],
        "last_error": None,
    }


__all__ = [
    "AgentState",
    "DEFAULT_MAX_EXECUTION_STEPS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_PRICING_RULE_ID",
    "TRUSTED_APPROVAL_FIELDS",
    "create_initial_state",
    "sanitize_llm_state_update",
]
