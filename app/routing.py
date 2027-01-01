"""Deterministic conditional routing functions for the Day 9 LangGraph workflow.

All routing decisions inspect validated AgentState fields only.
The LLM is never permitted to directly choose an unauthorized external action.
Every routing function returns a valid registered node name and enforces
bounded retry/step limits to prevent infinite loops.
"""
from __future__ import annotations

from app.state import AgentState


def route_after_intent(state: AgentState) -> str:
    """Route after classify_intent_node (Day 12 intent-first conditional routing)."""
    intent = str(state.get("request_intent") or "quotation").strip().lower()
    if intent in {"policy_query", "mixed"}:
        return "retrieve_documents_node"
    if intent in {"hotel_search", "hotel_rate_search", "transport_search", "sightseeing_search", "itinerary_request"}:
        return "catalog_query_node"
    if intent in {"hotel_preference_update", "traveller_update"}:
        return "preference_update_node"
    if intent in {"greeting", "general_travel_question", "status_query", "unrelated"}:
        return "conversational_response_node"
    return "parse_trip_request_node"


def route_after_retrieval(state: AgentState) -> str:
    """Route after retrieve_documents_node."""
    intent = str(state.get("request_intent") or "policy_query").strip().lower()
    if intent == "mixed":
        return "parse_trip_request_node"
    return "grounded_policy_response_node"


def route_after_validation(state: AgentState) -> str:
    """Route after validate_request_node."""
    if state.get("workflow_status") == "error":
        return "error_handler_node"
    missing = state.get("missing_fields") or []
    trip = state.get("trip_request") or {}
    if missing or not (
        trip.get("destination")
        and trip.get("start_date")
        and trip.get("end_date")
        and trip.get("adults")
    ):
        return "clarification_node"
    return "planner_node"


def route_after_executor(state: AgentState) -> str:
    """Route after executor_node (bounded plan execution loop)."""
    if state.get("workflow_status") == "error":
        return "error_handler_node"

    steps_taken = int(state.get("execution_steps_taken") or 0)
    max_steps = int(state.get("max_execution_steps") or 12)
    if steps_taken >= max_steps:
        return "error_handler_node"

    plan = state.get("plan") or []
    current_step = int(state.get("current_step") or 0)
    if current_step < len(plan):
        return "executor_node"
    return "validate_tool_results_node"


def route_after_tool_validation(state: AgentState) -> str:
    """Route after validate_tool_results_node."""
    if state.get("tool_results_valid"):
        return "finalize_itinerary_node"

    if state.get("workflow_status") == "error":
        return "error_handler_node"

    retry_count = int(state.get("retry_count") or 0)
    max_retries = int(state.get("max_retries") or 2)
    # Allow one controlled retry with relaxed category/vehicle preferences
    if retry_count < max_retries and not state.get("relax_preferences"):
        return "planner_node"
    return "error_handler_node"


def route_after_price(state: AgentState) -> str:
    """Route after calculate_price_node."""
    if state.get("workflow_status") == "error" or not state.get("pricing_breakdown"):
        return "error_handler_node"
    return "budget_validation_node"


def route_after_budget_validation(state: AgentState) -> str:
    """Route after budget_validation_node."""
    if state.get("workflow_status") == "error":
        return "error_handler_node"
    if not state.get("budget_exceeded"):
        return "generate_pdf_node"

    retry_count = int(state.get("retry_count") or 0)
    max_retries = int(state.get("max_retries") or 2)
    if state.get("workflow_status") == "replanning_budget" and retry_count <= max_retries:
        return "planner_node"
    return "error_handler_node"


def route_after_pdf(state: AgentState) -> str:
    """Route after generate_pdf_node."""
    if state.get("workflow_status") == "error" or not state.get("pdf_path"):
        return "error_handler_node"
    return "human_approval_node"


def route_after_human_approval(state: AgentState) -> str:
    """Route after human_approval_node."""
    status = str(state.get("approval_status") or "").strip().lower()
    if status == "approved":
        return "verify_approval_node"
    if status == "revision_requested":
        return "planner_node"
    if status == "rejected":
        return "final_response_node"
    return "error_handler_node"


def route_after_verify_approval(state: AgentState) -> str:
    """Route after verify_approval_node."""
    if state.get("approval_verified") and state.get("approved"):
        return "send_quotation_node"
    return "error_handler_node"


def route_after_send(state: AgentState) -> str:
    """Route after send_quotation_node."""
    if state.get("delivery_status") in {"sent", "duplicate_prevented"}:
        return "final_response_node"
    return "error_handler_node"


__all__ = [
    "route_after_budget_validation",
    "route_after_executor",
    "route_after_human_approval",
    "route_after_intent",
    "route_after_pdf",
    "route_after_retrieval",
    "route_after_send",
    "route_after_tool_validation",
    "route_after_validation",
    "route_after_verify_approval",
]
