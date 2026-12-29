from pathlib import Path

from langchain_core.messages import HumanMessage

from app.graph import TRAVEL_WORKFLOW_NODES, build_graph, build_travel_graph
from app.llm import OfflineLLM
from app.nodes import _build_workflow_nodes
from app.state import create_initial_state
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from scripts.demo_end_to_end import seed_synthetic_dataset


def run(graph, thread, text):
    return graph.invoke({"messages": [HumanMessage(content=text)]}, {"configurable": {"thread_id": thread}})


def test_lookup_runs_end_to_end():
    out = run(build_graph(OfflineLLM()), "t1", "find Hyderabad")
    assert "Here is what I found" in out["messages"][-1].content
    assert not out.get("pending_action")


def test_risky_tool_waits_for_approval():
    graph = build_graph(OfflineLLM())
    out = run(graph, "t2", "send Ravi: your order is ready")
    assert out["pending_action"]["name"] == "send_message"

    config = {"configurable": {"thread_id": "t2"}}
    graph.update_state(config, {"approved": True}, as_node="agent")
    out = graph.invoke(None, config)
    assert not out.get("pending_action")
    assert "(demo) message to Ravi" in out["messages"][-1].content


def test_plain_question_gets_an_answer():
    out = run(build_graph(OfflineLLM()), "t3", "hello")
    assert out["messages"][-1].content


# --- Day 9 Plan-and-Execute LangGraph tests ---


def test_travel_graph_registers_all_required_nodes_and_compiles(tmp_path: Path):
    graph = build_travel_graph(
        llm=OfflineLLM(),
        data_dir=tmp_path,
        output_dir=tmp_path / "out",
        approval_registry=ApprovalRegistry(),
        delivery_store=DeliveryStore(),
    )
    registered = set(graph.get_graph().nodes.keys())
    for node_name in TRAVEL_WORKFLOW_NODES:
        assert node_name in registered, f"Missing node: {node_name}"
    assert len(TRAVEL_WORKFLOW_NODES) == 15


def test_planner_creates_structured_plan_and_executor_retrieves_fixture_data(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    seed_synthetic_dataset(data_dir)
    nodes = _build_workflow_nodes(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        approval_registry=ApprovalRegistry(),
        delivery_store=DeliveryStore(),
    )
    state = create_initial_state(
        "Plan a 5-day, 4-night Munnar trip for 4 adults from January 10 to January 14, 2027, "
        "with a 3-star hotel, AC SUV and a budget of INR 60000."
    )
    state.update(nodes["parse_trip_request_node"](state))
    state.update(nodes["validate_request_node"](state))
    assert state["workflow_status"] == "validated"

    state.update(nodes["planner_node"](state))
    tool_names = [s["tool"] for s in state["plan"]]
    assert tool_names == ["search_hotel_rates", "search_transport_rates", "get_sightseeing_info"]

    # Execute all 3 planned steps
    for _ in range(3):
        state.update(nodes["executor_node"](state))

    assert len(state["hotel_options"]) >= 1
    assert len(state["transport_options"]) >= 1
    assert len(state["sightseeing_options"]) == 2
    assert state["current_step"] == 3


def test_missing_rates_stop_quotation_generation(tmp_path: Path):
    # Empty data dir -> catalog files missing -> safe error stop
    data_dir = tmp_path / "empty_data"
    data_dir.mkdir()
    graph = build_travel_graph(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        approval_registry=ApprovalRegistry(),
        delivery_store=DeliveryStore(),
    )
    out = graph.invoke(
        create_initial_state(
            "Plan a Munnar trip for 4 adults from 2027-01-10 to 2027-01-14 with 3-star hotel and SUV."
        ),
        {"configurable": {"thread_id": "missing-rates"}},
    )
    assert out["workflow_status"] == "error"
    assert not out.get("pdf_path")
    assert out["delivery_status"] == "not_sent"
    assert out["errors"]


def test_node_state_update_isolation_and_retry_limit(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    seed_synthetic_dataset(data_dir)
    nodes = _build_workflow_nodes(
        llm=OfflineLLM(),
        data_dir=data_dir,
        output_dir=tmp_path / "out",
        approval_registry=ApprovalRegistry(),
        delivery_store=DeliveryStore(),
    )
    state = create_initial_state("hello", max_execution_steps=1)
    state["plan"] = [
        {"tool": "search_hotel_rates", "args": {}},
        {"tool": "search_transport_rates", "args": {}},
    ]
    state["execution_steps_taken"] = 1
    update = nodes["executor_node"](state)
    assert update["workflow_status"] == "error"
    assert "step limit" in update["last_error"].lower()
