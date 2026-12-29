"""Demonstration of Day 10 Conversation Memory, Session Isolation, and RAG.

Uses mock external services and offline deterministic components so it runs
without API keys, internet access, or real customer data.

Usage:
    python -m scripts.demo_memory_rag
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.graph import build_travel_graph
from app.llm import OfflineLLM
from app.rag.embeddings import DeterministicHashEmbeddings
from app.rag.ingest import DEFAULT_KNOWLEDGE_BASE_DIR, ingest_documents
from app.state import create_initial_state
from app.tools.messaging import ApprovalRegistry, DeliveryStore
from scripts.demo_end_to_end import seed_synthetic_dataset


def main() -> None:
    llm = OfflineLLM()
    embedder = DeterministicHashEmbeddings()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        out_dir = tmp_path / "outputs"
        index_dir = tmp_path / "rag_index"
        data_dir.mkdir()
        out_dir.mkdir()

        seed_synthetic_dataset(data_dir)
        ingest_report = ingest_documents(
            knowledge_base_dir=DEFAULT_KNOWLEDGE_BASE_DIR,
            vector_store_dir=index_dir,
            embedding_provider=embedder,
        )
        print("=== RAG Index Ready ===")
        print(
            f"status={ingest_report['status']} | docs={ingest_report['documents_loaded']} | "
            f"chunks={ingest_report['chunks_created']} | model={ingest_report['embedding_model']} "
            f"({ingest_report['embedding_dimension']}d)"
        )

        approval_registry = ApprovalRegistry()
        delivery_store = DeliveryStore()
        graph = build_travel_graph(
            llm=llm,
            data_dir=data_dir,
            output_dir=out_dir,
            approval_registry=approval_registry,
            delivery_store=delivery_store,
            vector_store_dir=index_dir,
            embedding_provider=embedder,
        )

        # Scenario 1: Conversation Memory across multiple messages (missing dates NOT invented)
        print("\n--- Scenario 1: Multi-Turn Conversation Memory ---")
        cfg_a = {"configurable": {"thread_id": "cust-a-memory"}}
        out1 = graph.invoke(
            create_initial_state("Plan a 5-day Munnar trip for four adults."),
            cfg_a,
        )
        print("Turn 1 trip_request:", out1["trip_request"])
        print("Turn 1 missing_fields:", out1["missing_fields"])

        out2 = graph.invoke(Command(resume="My budget is ₹60,000."), cfg_a)
        print("Turn 2 trip_request:", out2["trip_request"])
        print("Turn 2 missing_fields:", out2["missing_fields"])

        out3 = graph.invoke(
            Command(resume="I prefer a three-star hotel and private AC SUV."),
            cfg_a,
        )
        print("Turn 3 trip_request:", out3["trip_request"])
        print("Turn 3 missing_fields (dates still NOT invented):", out3["missing_fields"])

        # Scenario 2: RAG Document Retrieval for policy question
        print("\n--- Scenario 2: RAG Document Retrieval ---")
        cfg_rag = {"configurable": {"thread_id": "cust-policy-q"}}
        rag_out = graph.invoke(
            create_initial_state("What is your cancellation and refund policy?"),
            cfg_rag,
        )
        print("retrieval_status:", rag_out["retrieval_status"])
        print("document_sources:", rag_out["document_sources"])
        print("grounded_response:\n" + str(rag_out.get("final_response")))

        # Scenario 3: Session Isolation (Customer A vs Customer B)
        print("\n--- Scenario 3: Session Isolation ---")
        cfg_b = {"configurable": {"thread_id": "cust-b-isolated"}}
        graph.invoke(
            create_initial_state("Plan a Goa trip for 2 adults with a budget of INR 35000."),
            cfg_b,
        )
        snap_a = graph.get_state(cfg_a).values
        snap_b = graph.get_state(cfg_b).values
        print(
            f"Customer A: dest={snap_a['trip_request'].get('destination')}, "
            f"budget={snap_a['trip_request'].get('budget')}, "
            f"adults={snap_a['trip_request'].get('adults')}"
        )
        print(
            f"Customer B: dest={snap_b['trip_request'].get('destination')}, "
            f"budget={snap_b['trip_request'].get('budget')}, "
            f"adults={snap_b['trip_request'].get('adults')}"
        )
        assert snap_a["trip_request"]["destination"] == "Munnar"
        assert snap_b["trip_request"]["destination"] == "Goa"
        assert snap_a["trip_request"]["budget"] != snap_b["trip_request"]["budget"]
        print("Isolation verified: Customer A and Customer B states are completely separate.")

        # Scenario 4: Full Quotation + Human Approval Workflow preserved
        print("\n--- Scenario 4: Quotation & Approval Workflow ---")
        cfg_q = {"configurable": {"thread_id": "cust-quote-full"}}
        q_out = graph.invoke(
            create_initial_state(
                "Plan a 5-day Munnar trip for 4 adults from 2027-01-10 to 2027-01-14 "
                "with a 3-star hotel, AC SUV and budget of INR 60000."
            ),
            cfg_q,
        )
        assert q_out.get("__interrupt__"), "Expected human approval interrupt"
        intr = q_out["__interrupt__"][0].value
        print(
            f"Paused for approval: type={intr['type']} | quote={intr['quote_id']} "
            f"v{intr['quote_version']} | total={intr['pricing_breakdown']['currency']} "
            f"{intr['pricing_breakdown']['total_price']}"
        )
        final_out = graph.invoke(
            Command(resume={"decision": "approve", "approved_by": "demo_manager"}),
            cfg_q,
        )
        print(
            f"Final status={final_out['workflow_status']} | "
            f"delivery_status={final_out['delivery_status']} | "
            f"ref={final_out['delivery_reference']}"
        )

    print("\nAll 4 Day 10 demonstration scenarios completed successfully.")


if __name__ == "__main__":
    main()
