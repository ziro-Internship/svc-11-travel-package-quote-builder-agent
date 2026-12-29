"""Tests for Day 9 conditional routing functions."""
from __future__ import annotations

from app.routing import (
    route_after_budget_validation,
    route_after_executor,
    route_after_human_approval,
    route_after_pdf,
    route_after_send,
    route_after_tool_validation,
    route_after_validation,
    route_after_verify_approval,
)


def test_route_after_validation():
    assert route_after_validation({"missing_fields": ["start_date"], "trip_request": {}}) == "clarification_node"
    assert (
        route_after_validation(
            {
                "missing_fields": [],
                "trip_request": {
                    "destination": "Munnar",
                    "start_date": "2027-01-10",
                    "end_date": "2027-01-14",
                    "adults": 4,
                },
            }
        )
        == "planner_node"
    )
    assert route_after_validation({"workflow_status": "error"}) == "error_handler_node"


def test_route_after_executor_bounds_steps():
    plan = [{"tool": "search_hotel_rates"}, {"tool": "search_transport_rates"}]
    assert (
        route_after_executor({"plan": plan, "current_step": 1, "execution_steps_taken": 1, "max_execution_steps": 10})
        == "executor_node"
    )
    assert (
        route_after_executor({"plan": plan, "current_step": 2, "execution_steps_taken": 2, "max_execution_steps": 10})
        == "validate_tool_results_node"
    )
    assert (
        route_after_executor({"plan": plan, "current_step": 0, "execution_steps_taken": 10, "max_execution_steps": 10})
        == "error_handler_node"
    )
    assert route_after_executor({"workflow_status": "error"}) == "error_handler_node"


def test_route_after_tool_validation():
    assert route_after_tool_validation({"tool_results_valid": True}) == "finalize_itinerary_node"
    assert (
        route_after_tool_validation(
            {"tool_results_valid": False, "retry_count": 1, "max_retries": 2, "relax_preferences": False}
        )
        == "planner_node"
    )
    assert (
        route_after_tool_validation(
            {"tool_results_valid": False, "retry_count": 2, "max_retries": 2, "relax_preferences": False}
        )
        == "error_handler_node"
    )
    assert route_after_tool_validation({"tool_results_valid": False, "workflow_status": "error"}) == "error_handler_node"


def test_route_after_budget_validation():
    assert route_after_budget_validation({"budget_exceeded": False}) == "generate_pdf_node"
    assert (
        route_after_budget_validation(
            {
                "budget_exceeded": True,
                "workflow_status": "replanning_budget",
                "retry_count": 1,
                "max_retries": 2,
            }
        )
        == "planner_node"
    )
    assert (
        route_after_budget_validation(
            {
                "budget_exceeded": True,
                "workflow_status": "error",
                "retry_count": 2,
                "max_retries": 2,
            }
        )
        == "error_handler_node"
    )


def test_route_after_pdf_and_approval_and_verify_and_send():
    assert route_after_pdf({"pdf_path": "outputs/Q1_v1.pdf"}) == "human_approval_node"
    assert route_after_pdf({"pdf_path": None}) == "error_handler_node"

    assert route_after_human_approval({"approval_status": "approved"}) == "verify_approval_node"
    assert route_after_human_approval({"approval_status": "revision_requested"}) == "planner_node"
    assert route_after_human_approval({"approval_status": "rejected"}) == "final_response_node"
    assert route_after_human_approval({"approval_status": "pending"}) == "error_handler_node"

    assert route_after_verify_approval({"approval_verified": True, "approved": True}) == "send_quotation_node"
    assert route_after_verify_approval({"approval_verified": False, "approved": True}) == "error_handler_node"

    assert route_after_send({"delivery_status": "sent"}) == "final_response_node"
    assert route_after_send({"delivery_status": "duplicate_prevented"}) == "final_response_node"
    assert route_after_send({"delivery_status": "blocked"}) == "error_handler_node"
