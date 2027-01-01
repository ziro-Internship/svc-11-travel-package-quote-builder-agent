"""The agent graphs (Days 5, 9-11).

Day 10 Memory & RAG + Day 9 Plan-and-Execute Travel Quotation Graph (``build_travel_graph``):

    START
      -> classify_intent_node
         -> (policy_query) retrieve_documents_node -> grounded_policy_response_node -> END
         -> (mixed) retrieve_documents_node -> parse_trip_request_node (context preserved)
         -> (quotation / follow_up) parse_trip_request_node
            -> validate_request_node
               -> (missing info) clarification_node [interrupt] -> parse_trip_request_node
               -> (valid) planner_node
                  -> executor_node (bounded loop)
                  -> validate_tool_results_node
                     -> (valid) finalize_itinerary_node
                        -> calculate_price_node
                        -> budget_validation_node
                           -> (within budget) generate_pdf_node
                              -> human_approval_node [interrupt]
                                 -> (approve) verify_approval_node
                                    -> send_quotation_node -> final_response_node -> END
                                 -> (revise) planner_node (new quote_version, approval invalidated)
                                 -> (reject) final_response_node -> END (no external action)
                           -> (exceeded, retry left) planner_node
                           -> (exceeded, max retries) error_handler_node -> final_response_node -> END
                     -> (missing rates, retry left) planner_node
                     -> (missing rates, max retries) error_handler_node -> final_response_node -> END

Starter compatibility graph (``build_graph``) is preserved so existing starter
graph/API tests remain unbroken.

Checkpointing & Session Isolation note:
``MemorySaver`` stores thread-isolated checkpoints strictly in process memory for
development/testing and does not survive application restarts. Production
deployments must associate each ``thread_id`` with an authenticated user session.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.guardrails import AuditLogger
from app.llm import get_llm
from app.nodes import _build_workflow_nodes
from app.prompts import load_system_prompt
from app.rag.embeddings import EmbeddingProvider
from app.rag.ingest import DEFAULT_VECTOR_STORE_DIR
from app.rag.retriever import DEFAULT_MIN_SCORE, DEFAULT_TOP_K
from app.routing import (
    route_after_budget_validation,
    route_after_executor,
    route_after_human_approval,
    route_after_intent,
    route_after_pdf,
    route_after_retrieval,
    route_after_send,
    route_after_tool_validation,
    route_after_validation,
    route_after_verify_approval,
)
from app.state import AgentState
from app.tools import NEEDS_APPROVAL, TOOLS
from app.tools.messaging import ApprovalRegistry, DeliveryStore

SYSTEM_PROMPT = load_system_prompt()

RAG_WORKFLOW_NODES: tuple[str, ...] = (
    "classify_intent_node",
    "catalog_query_node",
    "preference_update_node",
    "conversational_response_node",
    "retrieve_documents_node",
    "grounded_policy_response_node",
)

GUARDRAIL_WORKFLOW_NODES: tuple[str, ...] = (
    "validate_output_node",
)

TRAVEL_WORKFLOW_NODES: tuple[str, ...] = (
    "parse_trip_request_node",
    "validate_request_node",
    "clarification_node",
    "planner_node",
    "executor_node",
    "validate_tool_results_node",
    "finalize_itinerary_node",
    "calculate_price_node",
    "budget_validation_node",
    "generate_pdf_node",
    "human_approval_node",
    "verify_approval_node",
    "send_quotation_node",
    "final_response_node",
    "error_handler_node",
)


def build_travel_graph(
    llm: Any = None,
    checkpointer: Any = None,
    *,
    data_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    approval_registry: ApprovalRegistry | None = None,
    delivery_store: DeliveryStore | None = None,
    messaging_provider: Callable[[str, Path, str], dict[str, Any]] | None = None,
    vector_store_dir: Path | str = DEFAULT_VECTOR_STORE_DIR,
    embedding_provider: EmbeddingProvider | None = None,
    rag_top_k: int = DEFAULT_TOP_K,
    rag_min_score: float = DEFAULT_MIN_SCORE,
    audit_logger: AuditLogger | None = None,
):
    """Build and compile the Day 11 Guardrailed Travel Quote Builder graph."""
    nodes = _build_workflow_nodes(
        llm=llm,
        data_dir=data_dir,
        output_dir=output_dir,
        approval_registry=approval_registry,
        delivery_store=delivery_store,
        messaging_provider=messaging_provider,
        vector_store_dir=vector_store_dir,
        embedding_provider=embedding_provider,
        rag_top_k=rag_top_k,
        rag_min_score=rag_min_score,
        audit_logger=audit_logger,
    )

    g = StateGraph(AgentState)
    for node_name in (*RAG_WORKFLOW_NODES, *TRAVEL_WORKFLOW_NODES, *GUARDRAIL_WORKFLOW_NODES):
        g.add_node(node_name, nodes[node_name])

    # Day 10/12 Entry: Intent classification & conditional workflow routing
    g.add_edge(START, "classify_intent_node")
    g.add_conditional_edges(
        "classify_intent_node",
        route_after_intent,
        {
            "retrieve_documents_node": "retrieve_documents_node",
            "catalog_query_node": "catalog_query_node",
            "preference_update_node": "preference_update_node",
            "conversational_response_node": "conversational_response_node",
            "parse_trip_request_node": "parse_trip_request_node",
        },
    )
    g.add_edge("catalog_query_node", "validate_output_node")
    g.add_edge("preference_update_node", "validate_output_node")
    g.add_edge("conversational_response_node", "validate_output_node")
    g.add_conditional_edges(
        "retrieve_documents_node",
        route_after_retrieval,
        {
            "grounded_policy_response_node": "grounded_policy_response_node",
            "parse_trip_request_node": "parse_trip_request_node",
        },
    )
    g.add_edge("grounded_policy_response_node", "validate_output_node")

    # Request parsing & validation
    g.add_edge("parse_trip_request_node", "validate_request_node")
    g.add_conditional_edges(
        "validate_request_node",
        route_after_validation,
        {
            "planner_node": "planner_node",
            "clarification_node": "clarification_node",
            "error_handler_node": "error_handler_node",
        },
    )
    g.add_edge("clarification_node", "parse_trip_request_node")

    # Plan & execute loop
    g.add_edge("planner_node", "executor_node")
    g.add_conditional_edges(
        "executor_node",
        route_after_executor,
        {
            "executor_node": "executor_node",
            "validate_tool_results_node": "validate_tool_results_node",
            "error_handler_node": "error_handler_node",
        },
    )
    g.add_conditional_edges(
        "validate_tool_results_node",
        route_after_tool_validation,
        {
            "finalize_itinerary_node": "finalize_itinerary_node",
            "planner_node": "planner_node",
            "error_handler_node": "error_handler_node",
        },
    )

    # Itinerary, deterministic pricing & budget check
    g.add_edge("finalize_itinerary_node", "calculate_price_node")
    g.add_edge("calculate_price_node", "budget_validation_node")
    g.add_conditional_edges(
        "budget_validation_node",
        route_after_budget_validation,
        {
            "generate_pdf_node": "generate_pdf_node",
            "planner_node": "planner_node",
            "error_handler_node": "error_handler_node",
        },
    )

    # PDF generation & human approval interrupt
    g.add_conditional_edges(
        "generate_pdf_node",
        route_after_pdf,
        {
            "human_approval_node": "human_approval_node",
            "error_handler_node": "error_handler_node",
        },
    )
    g.add_conditional_edges(
        "human_approval_node",
        route_after_human_approval,
        {
            "verify_approval_node": "verify_approval_node",
            "planner_node": "planner_node",
            "final_response_node": "final_response_node",
            "error_handler_node": "error_handler_node",
        },
    )
    g.add_conditional_edges(
        "verify_approval_node",
        route_after_verify_approval,
        {
            "send_quotation_node": "send_quotation_node",
            "error_handler_node": "error_handler_node",
        },
    )
    g.add_conditional_edges(
        "send_quotation_node",
        route_after_send,
        {
            "final_response_node": "final_response_node",
            "error_handler_node": "error_handler_node",
        },
    )

    # Error handling, output guardrail & terminal node
    g.add_edge("error_handler_node", "final_response_node")
    g.add_edge("final_response_node", "validate_output_node")
    g.add_edge("validate_output_node", END)

    return g.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def build_graph(llm=None, checkpointer=None):
    """Build the starter tool-calling compatibility graph (preserves Day 1-8 tests)."""
    model = (llm or get_llm()).bind_tools(TOOLS)

    def agent(state: AgentState):
        reply = model.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    def after_agent(state: AgentState):
        last = state["messages"][-1]
        return "approval" if isinstance(last, AIMessage) and last.tool_calls else END

    def approval(state: AgentState):
        calls = state["messages"][-1].tool_calls
        risky = [c for c in calls if c["name"] in NEEDS_APPROVAL]
        if risky and not state.get("approved"):
            return {"pending_action": risky[0]}
        return {"pending_action": None, "approved": False}

    def after_approval(state: AgentState):
        return END if state.get("pending_action") else "tools"

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("approval", approval)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["approval", END])
    g.add_conditional_edges("approval", after_approval, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    from dotenv import load_dotenv
    from langgraph.types import Command

    from app.state import create_initial_state

    load_dotenv()
    travel_graph = build_travel_graph()
    config = {"configurable": {"thread_id": "cli-travel"}}
    print("Travel Package Quote Builder Agent (Ctrl+C to stop).")
    user_text = input("Describe your trip request > ").strip()
    out = travel_graph.invoke(create_initial_state(user_text), config)
    while out.get("__interrupt__"):
        payload = out["__interrupt__"][0].value
        print(f"\n[INTERRUPT] {payload.get('type')}: {payload.get('message') or payload.get('notice')}")
        if payload.get("type") == "clarification_required":
            answer = input("Your answer > ").strip()
            out = travel_graph.invoke(Command(resume=answer), config)
        elif payload.get("type") == "human_approval_required":
            print(f"Quote {payload.get('quote_id')} v{payload.get('quote_version')} | PDF: {payload.get('pdf_path')}")
            decision = input("Decision (approve/revise/reject) > ").strip().lower()
            out = travel_graph.invoke(Command(resume={"decision": decision, "approved_by": "cli_reviewer"}), config)
        else:
            break
    print(out.get("final_response") or out["messages"][-1].content)
