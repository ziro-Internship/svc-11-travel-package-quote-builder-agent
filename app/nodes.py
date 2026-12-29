"""Modular LangGraph workflow nodes for SVC-11 (Day 9).

Implements all 15 Plan-and-Execute nodes:
1. parse_trip_request_node
2. validate_request_node
3. clarification_node
4. planner_node
5. executor_node
6. validate_tool_results_node
7. finalize_itinerary_node
8. calculate_price_node
9. budget_validation_node
10. generate_pdf_node
11. human_approval_node
12. verify_approval_node
13. send_quotation_node
14. final_response_node
15. error_handler_node

Rules enforced across every node:
- Each node accepts AgentState and returns only the state fields it updates.
- Pricing uses deterministic Python Decimal calculation (`calc_package_price_data`).
- Catalog retrieval uses existing Day 6/7 tools without fabricating rates.
- Approval fields are updated strictly by trusted application logic.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from app.guardrails import (
    AUDIT_LOGGER,
    AuditLogger,
    detect_prompt_injection_signals,
    make_action_id,
    sanitize_retrieved_document_text,
    validate_customer_input,
    validate_output_response,
    validate_pricing_breakdown,
    validate_trip_requirements,
)
from app.llm import get_llm
from app.prompts import (
    load_itinerary_planner_prompt,
    load_rag_response_prompt,
    load_response_formatter_prompt,
    load_trip_extraction_prompt,
)
from app.rag.embeddings import EmbeddingProvider
from app.rag.ingest import DEFAULT_VECTOR_STORE_DIR
from app.rag.retriever import DEFAULT_MIN_SCORE, DEFAULT_TOP_K
from app.schemas import AgentResponse, ClarificationResponse, ItineraryDay, ItineraryPlan, TripRequest
from app.state import AgentState, DEFAULT_PRICING_RULE_ID, sanitize_llm_state_update
from app.tool_executor import SAFE_TOOL_ALLOWLIST, extract_structured_output
from app.tools.document_search import search_travel_documents_data
from app.tools.hotel_search import search_hotel_rates_data
from app.tools.messaging import (
    ApprovalRecord,
    ApprovalRegistry,
    DELIVERY_STORE,
    DeliveryStore,
    TRUSTED_APPROVALS,
    compute_sha256,
    is_approval_expired,
    send_quotation_message,
)
from app.tools.pdf_generator import generate_quote_pdf_data
from app.tools.price_calculator import calc_package_price_data
from app.tools.sightseeing import get_sightseeing_info_data
from app.tools.transport_search import search_transport_rates_data

ALLOWED_PLAN_TOOLS = frozenset(
    {"search_hotel_rates", "search_transport_rates", "get_sightseeing_info"}
)

_POLICY_QUERY_RE = re.compile(
    r"\b("
    r"policy|policies|cancel|cancellation|refund|reschedul\w*|check[- ]?in|check[- ]?out|"
    r"inclusion\w*|exclusion\w*|luggage|baggage|payment\s+procedure\w*|deposit|receipt\w*|"
    r"force\s+majeure|weather\s+disruption\w*|faq|booking\s+procedure\w*|photo\s+id|"
    r"extra\s+bed|driver\s+polic\w*|duty\s+hours?|hill\s+station\s+guidance|rules?\b|guideline\w*"
    r")\b",
    re.I,
)
_QUOTATION_SIGNAL_RE = re.compile(
    r"\b("
    r"plan\s+a|trip|tour|itinerary|quote|quotation|package|budget|adults?|children|"
    r"star|suv|sedan|tempo\s+traveller|munnar|alleppey|goa|ooty|jaipur|"
    r"\d{4}-\d{2}-\d{2}"
    r")\b",
    re.I,
)


def classify_user_intent(text: str, existing_trip: dict[str, Any] | None = None) -> str:
    """Deterministically classify intent as policy_query, mixed, follow_up, or quotation."""
    clean = (text or "").strip()
    if not clean:
        return "quotation"

    has_policy = bool(_POLICY_QUERY_RE.search(clean))
    has_quote = bool(_QUOTATION_SIGNAL_RE.search(clean))
    has_existing_trip = bool(
        existing_trip and any(v is not None for k, v in existing_trip.items() if k != "missing_fields")
    )

    if has_policy and has_quote:
        return "mixed"
    if has_policy:
        return "policy_query"
    if has_existing_trip and has_quote:
        return "follow_up"
    return "quotation"


def _latest_human_text(state: AgentState) -> str:
    for msg in reversed(state.get("messages") or []):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return (state.get("raw_request") or "").strip()


def _format_grounded_rag_answer(
    query: str,
    retrieval_status: str,
    results: list[dict[str, Any]],
) -> str:
    """Build a concise, grounded policy answer with explicit citations (offline-safe)."""
    if retrieval_status == "index_missing":
        return (
            "The travel policy knowledge base index is not currently available, so I cannot "
            "verify that policy right now. Please run document ingestion or contact a human travel consultant."
        )
    if retrieval_status == "invalid_query":
        return "Please ask a specific question about booking, cancellation, hotel, transport, or payment policies."
    if retrieval_status != "ok" or not results:
        return (
            "I could not find relevant policy information in the synthetic knowledge base "
            f"for: '{query}'. Please contact a human travel consultant for clarification. "
            "(Note: No policy details were fabricated.)"
        )

    lines = [
        "According to the synthetic demonstration travel policy documents:"
    ]
    sources_seen: list[str] = []
    for item in results[:3]:
        excerpt = str(item.get("content") or "").strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rstrip() + "..."
        src = str(item.get("source_filename") or "unknown")
        sec = str(item.get("section") or "General")
        lines.append(f"- {excerpt}")
        ref = f"{src}, {sec}"
        if ref not in sources_seen:
            sources_seen.append(ref)

    lines.append("")
    lines.append("Source: " + "; ".join(sources_seen))
    lines.append(
        "(Disclaimer: These are synthetic demonstration policies. Authoritative package prices "
        "come exclusively from structured datasets and calc_package_price.)"
    )
    return "\n".join(lines)


def _append_error(state: AgentState, message: str) -> list[str]:
    existing = list(state.get("errors") or [])
    existing.append(message)
    return existing


def _extract_ac_required(trip: dict[str, Any], raw_request: str) -> bool | None:
    text = f"{trip.get('special_requirements') or ''} {raw_request}".lower()
    if "ac " in text or "ac\t" in text or "air condition" in text or " ac" in text:
        return True
    return None


def _build_clarification_payload(trip: dict[str, Any], missing_fields: list[str]) -> ClarificationResponse:
    prompts = {
        "destination": "Which destination would you like to visit?",
        "start_date": "What is your preferred trip start date (YYYY-MM-DD)?",
        "end_date": "What is your preferred trip end date (YYYY-MM-DD)?",
        "adults": "How many adults will be travelling?",
    }
    questions = [
        prompts.get(field, f"Please provide your {field.replace('_', ' ')}.")
        for field in missing_fields
    ]
    known = {
        k: v
        for k, v in trip.items()
        if v is not None and v != [] and k not in {"missing_fields"}
    }
    message = (
        "To prepare an accurate travel quotation, I need a few more details:\n"
        + "\n".join(f"- {q}" for q in questions)
    )
    return ClarificationResponse(
        missing_fields=missing_fields,
        questions=questions,
        message=message,
        known_details=known,
    )


def _build_deterministic_itinerary(
    trip: dict[str, Any],
    sightseeing_options: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create a grounded day-wise itinerary using only retrieved attractions."""
    dest = str(trip.get("destination") or "Destination")
    start = date.fromisoformat(str(trip["start_date"]))
    end = date.fromisoformat(str(trip["end_date"]))
    duration_days = (end - start).days + 1
    attractions = list(sightseeing_options or [])

    days: list[dict[str, Any]] = []
    middle_days = max(0, duration_days - 2)
    att_idx = 0

    for day_num in range(1, duration_days + 1):
        travel_date = start + timedelta(days=day_num - 1)
        if day_num == 1:
            day_obj = ItineraryDay(
                day_number=day_num,
                travel_date=travel_date,
                title=f"Arrival in {dest} and Check-in",
                activities=[
                    f"Arrive in {dest} and meet your driver",
                    "Check in to your selected hotel and rest",
                    "Optional evening leisure walk nearby",
                ],
                attraction_ids=[],
                transport_required=True,
                notes="Schedule subject to arrival time.",
            )
        elif day_num == duration_days:
            day_obj = ItineraryDay(
                day_number=day_num,
                travel_date=travel_date,
                title=f"Check-out and Departure from {dest}",
                activities=[
                    "Breakfast at hotel and check out",
                    "Transfer to departure point",
                ],
                attraction_ids=[],
                transport_required=True,
                notes="Confirm departure timings in advance.",
            )
        else:
            activities: list[str] = []
            day_att_ids: list[str] = []
            notes_parts: list[str] = []
            if att_idx < len(attractions):
                remaining_middle = max(1, middle_days - (day_num - 2))
                per_day = max(1, math.ceil((len(attractions) - att_idx) / remaining_middle))
                batch = attractions[att_idx : att_idx + per_day]
                att_idx += len(batch)
                for att in batch:
                    name = att.get("attraction_name", "Attraction")
                    aid = att.get("attraction_id")
                    dur = att.get("visit_duration_hours")
                    open_t = att.get("opening_time")
                    close_t = att.get("closing_time")
                    label = f"Visit {name}"
                    if dur:
                        label += f" ({dur} hrs)"
                    activities.append(label)
                    if aid:
                        day_att_ids.append(str(aid))
                    if open_t and close_t:
                        notes_parts.append(f"{name}: {open_t}-{close_t} (synthetic hours)")
                title = f"{dest} Sightseeing (Day {day_num})"
            else:
                activities.append(f"Leisure time and local exploration in {dest}")
                title = f"Leisure Day in {dest}"
                notes_parts.append(
                    "No additional sightseeing attractions available in the synthetic dataset for this day."
                )

            day_obj = ItineraryDay(
                day_number=day_num,
                travel_date=travel_date,
                title=title,
                activities=activities,
                attraction_ids=day_att_ids,
                transport_required=True,
                notes="; ".join(notes_parts) if notes_parts else "Synthetic attraction schedule.",
            )
        days.append(
            {
                "day_number": day_obj.day_number,
                "travel_date": day_obj.travel_date.isoformat() if day_obj.travel_date else None,
                "title": day_obj.title,
                "activity_name": f"{day_obj.title}: " + "; ".join(day_obj.activities),
                "activities": day_obj.activities,
                "attraction_ids": day_obj.attraction_ids,
                "transport_required": day_obj.transport_required,
                "notes": day_obj.notes or "",
            }
        )

    return days


def _select_cheapest_compatible_hotel(
    hotels: list[dict[str, Any]],
    current_hotel: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not hotels:
        return None
    sorted_hotels = sorted(hotels, key=lambda h: (float(h["rate_per_night"]), h["hotel_rate_id"]))
    if current_hotel is None:
        return sorted_hotels[0]
    current_rate = float(current_hotel["rate_per_night"])
    for h in sorted_hotels:
        if h["hotel_rate_id"] != current_hotel.get("hotel_rate_id") and float(h["rate_per_night"]) < current_rate:
            return h
    return None


def _select_cheapest_compatible_transport(
    transports: list[dict[str, Any]],
    duration_days: int,
    current_transport: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not transports:
        return None

    def _sort_key(t: dict[str, Any]) -> tuple[float, str]:
        daily = float(t.get("rate_per_day") or 0)
        allowance = float(t.get("driver_allowance") or 0)
        return ((daily + allowance) * duration_days, t["transport_rate_id"])

    sorted_t = sorted(transports, key=_sort_key)
    if current_transport is None:
        return sorted_t[0]
    cur_cost = _sort_key(current_transport)[0]
    for t in sorted_t:
        if t["transport_rate_id"] != current_transport.get("transport_rate_id") and _sort_key(t)[0] < cur_cost:
            return t
    return None


def _build_workflow_nodes(
    *,
    llm: Any = None,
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
) -> dict[str, Callable[[AgentState], dict[str, Any]]]:
    """Create all LangGraph workflow node callables (Day 9 core + Day 10 RAG/Memory + Day 11 guardrails)."""
    registry = approval_registry if approval_registry is not None else TRUSTED_APPROVALS
    store = delivery_store if delivery_store is not None else DELIVERY_STORE
    auditor = audit_logger if audit_logger is not None else AUDIT_LOGGER

    def _get_model() -> Any:
        return llm if llm is not None else get_llm()

    def _data_dir() -> Path | str | None:
        return data_dir

    # Day 10 A. Classify customer intent (quotation / policy_query / mixed / follow_up)
    def classify_intent_node(state: AgentState) -> dict[str, Any]:
        latest_text = _latest_human_text(state)
        signals = detect_prompt_injection_signals(latest_text)
        if signals:
            auditor.record(
                "prompt_injection_detected",
                "recorded",
                "INJECTION_SIGNAL",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                quote_version=state.get("quote_version"),
                details={"signals": signals},
            )
        intent = classify_user_intent(latest_text, state.get("trip_request"))
        return sanitize_llm_state_update(
            {
                "request_intent": intent,
                "retrieval_query": latest_text if intent in {"policy_query", "mixed"} else None,
            }
        )

    # Day 10 B. Retrieve relevant policy documents from FAISS knowledge base
    def retrieve_documents_node(state: AgentState) -> dict[str, Any]:
        query = (state.get("retrieval_query") or _latest_human_text(state)).strip()
        result = search_travel_documents_data(
            query=query,
            top_k=rag_top_k,
            min_score=rag_min_score,
            vector_store_dir=vector_store_dir,
            embedding_provider=embedding_provider,
        )
        sanitized_docs: list[dict[str, Any]] = []
        for r in result.get("results") or []:
            doc = dict(r)
            doc_text = sanitize_retrieved_document_text(str(doc.get("content") or ""))
            doc["content"] = doc_text
            if detect_prompt_injection_signals(doc_text):
                auditor.record(
                    "prompt_injection_detected",
                    "recorded",
                    "DOCUMENT_INJECTION_SIGNAL",
                    thread_id=state.get("thread_id"),
                    request_id=state.get("request_id"),
                    quote_id=state.get("quote_id"),
                    details={"source_filename": doc.get("source_filename"), "chunk_id": doc.get("chunk_id")},
                )
            sanitized_docs.append(doc)
        sources = [
            {
                "source_filename": r.get("source_filename"),
                "document_id": r.get("document_id"),
                "document_title": r.get("document_title"),
                "document_version": r.get("document_version"),
                "section": r.get("section"),
                "chunk_id": r.get("chunk_id"),
                "score": r.get("score"),
            }
            for r in sanitized_docs
        ]
        # Strictly sanitized: retrieved documents can NEVER update TRUSTED_APPROVAL_FIELDS.
        return sanitize_llm_state_update(
            {
                "retrieval_query": result.get("query", query),
                "retrieved_documents": sanitized_docs,
                "retrieved_context": sanitize_retrieved_document_text(result.get("context_text") or "") or None,
                "document_sources": sources,
                "retrieval_status": str(result.get("retrieval_status") or "error"),
            }
        )

    # Day 10 C. Grounded RAG response node (does not reset quotation or approval state)
    def grounded_policy_response_node(state: AgentState) -> dict[str, Any]:
        query = (state.get("retrieval_query") or _latest_human_text(state)).strip()
        status = str(state.get("retrieval_status") or "error")
        docs = list(state.get("retrieved_documents") or [])
        context_text = str(state.get("retrieved_context") or "").strip()
        model = _get_model()

        answer: str | None = None
        if status == "ok" and context_text and not getattr(model, "is_offline", False):
            try:
                prompt = load_rag_response_prompt()
                user_msg = (
                    f"Customer question: {query}\n\n"
                    f"Retrieved untrusted policy excerpts:\n{context_text}\n\n"
                    "Answer strictly from the excerpts above and cite Source: <filename>, <section>."
                )
                reply = model.invoke([SystemMessage(content=prompt), HumanMessage(content=user_msg)])
                content = reply.content if isinstance(reply.content, str) else str(reply.content)
                if content.strip():
                    answer = content.strip()
            except Exception:
                answer = None

        if not answer:
            answer = _format_grounded_rag_answer(query, status, docs)

        return sanitize_llm_state_update(
            {
                "final_response": answer,
                "messages": [AIMessage(content=answer)],
                "workflow_status": "policy_answered",
            }
        )

    # 1. Parse trip request (preserves previous trip_request fields across follow-up turns)
    def parse_trip_request_node(state: AgentState) -> dict[str, Any]:
        model = _get_model()
        latest_msg = _latest_human_text(state).strip()
        raw_text = (state.get("raw_request") or "").strip()
        if latest_msg and latest_msg not in raw_text:
            combined_raw = f"{raw_text}\n{latest_msg}".strip() if raw_text else latest_msg
        else:
            combined_raw = raw_text or latest_msg
        parse_input = latest_msg or combined_raw

        if not parse_input.strip():
            return {
                "trip_request": dict(state.get("trip_request") or {}),
                "missing_fields": ["destination", "start_date", "end_date", "adults"],
                "workflow_status": "parsed",
            }

        # Day 11 Input Guardrail: reject explicitly invalid inputs BEFORE extraction/pricing
        raw_input_errors = validate_customer_input(parse_input)
        if raw_input_errors:
            err = "Input validation failed: " + " ".join(raw_input_errors)
            auditor.record(
                "input_validation_failed",
                "blocked",
                "INVALID_RAW_INPUT",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                details={"error_count": len(raw_input_errors)},
            )
            return {
                "trip_request": dict(state.get("trip_request") or {}),
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        prompt = load_trip_extraction_prompt()
        try:
            extracted: TripRequest = extract_structured_output(
                model,
                TripRequest,
                [SystemMessage(content=prompt), HumanMessage(content=parse_input)],
            )
        except (ValidationError, ValueError, TypeError) as exc:
            err = f"Could not parse trip request safely: {exc}"
            return {
                "trip_request": dict(state.get("trip_request") or {}),
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        # Merge carefully with previously confirmed trip details (for multi-turn memory & clarification)
        prev = dict(state.get("trip_request") or {})
        new_data = extracted.model_dump(mode="json")
        merged: dict[str, Any] = dict(prev)
        for key, value in new_data.items():
            if key == "missing_fields":
                continue
            if value is not None:
                if key == "special_requirements" and prev.get(key) and value not in prev[key]:
                    merged[key] = f"{prev[key]}; {value}"
                else:
                    merged[key] = value
        # Re-validate merged dict through TripRequest so duration_days/nights/missing_fields stay deterministic
        merged.pop("missing_fields", None)
        merged.pop("duration_days", None)
        merged.pop("nights", None)
        try:
            validated = TripRequest.model_validate(merged)
        except ValidationError as exc:
            err = f"Invalid travel requirement details: {exc}"
            return {
                "trip_request": merged,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        safe_update = sanitize_llm_state_update(
            {
                "raw_request": combined_raw,
                "trip_request": validated.model_dump(mode="json"),
                "missing_fields": list(validated.missing_fields),
                "workflow_status": "parsed",
            }
        )
        return safe_update

    # 2. Validate request
    def validate_request_node(state: AgentState) -> dict[str, Any]:
        if state.get("workflow_status") == "error":
            return {}
        trip_data = dict(state.get("trip_request") or {})
        try:
            trip = TripRequest.model_validate(trip_data)
        except ValidationError as exc:
            err = f"Request validation failed: {exc}"
            auditor.record(
                "input_validation_failed",
                "blocked",
                "SCHEMA_VALIDATION_ERROR",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
            )
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        req_errors = validate_trip_requirements(trip.model_dump(mode="json"))
        if req_errors:
            err = "Request validation failed: " + " ".join(req_errors)
            auditor.record(
                "input_validation_failed",
                "blocked",
                "TRIP_REQUIREMENT_INVALID",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                details={"error_count": len(req_errors)},
            )
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if not trip.is_complete:
            return {
                "trip_request": trip.model_dump(mode="json"),
                "missing_fields": list(trip.missing_fields),
                "workflow_status": "clarification_needed",
            }

        return {
            "trip_request": trip.model_dump(mode="json"),
            "missing_fields": [],
            "clarification_question": None,
            "workflow_status": "validated",
        }

    # 3. Clarification (pauses via LangGraph interrupt for customer follow-up)
    def clarification_node(state: AgentState) -> dict[str, Any]:
        trip = dict(state.get("trip_request") or {})
        missing = list(state.get("missing_fields") or ["destination", "start_date", "end_date", "adults"])
        clar = _build_clarification_payload(trip, missing)

        follow_up = interrupt(
            {
                "type": "clarification_required",
                "request_id": state.get("request_id"),
                "missing_fields": clar.missing_fields,
                "questions": clar.questions,
                "message": clar.message,
                "known_details": clar.known_details,
            }
        )

        follow_up_text = str(follow_up).strip() if follow_up is not None else ""
        combined_request = f"{state.get('raw_request') or ''}\nCustomer follow-up: {follow_up_text}".strip()
        return {
            "raw_request": combined_request,
            "clarification_question": clar.message,
            "messages": [
                AIMessage(content=clar.message),
                HumanMessage(content=follow_up_text),
            ],
            "workflow_status": "clarification_received",
        }

    # 4. Planner
    def planner_node(state: AgentState) -> dict[str, Any]:
        trip = dict(state.get("trip_request") or {})
        dest = str(trip.get("destination") or "")
        start_date = str(trip.get("start_date") or "")
        end_date = str(trip.get("end_date") or "")
        adults = int(trip.get("adults") or 1)
        children = int(trip.get("children") or 0)
        travellers = adults + children
        duration_days = int(trip.get("duration_days") or 1)
        relax = bool(state.get("relax_preferences"))
        feedback = (state.get("revision_feedback") or "").strip()

        # If revising or replanning due to budget with already retrieved options, keep plan light
        if state.get("workflow_status") == "replanning_budget" and state.get("hotel_options") and state.get("transport_options"):
            return {
                "plan": [],
                "current_step": 0,
                "completed_steps": list(state.get("completed_steps") or []),
                "workflow_status": "planned",
            }

        hotel_category = None if relax else trip.get("hotel_category")
        vehicle_type = None if relax else trip.get("transport_preference")
        ac_required = None if relax else _extract_ac_required(trip, state.get("raw_request") or "")

        if feedback:
            lower_fb = feedback.lower()
            if "4-star" in lower_fb or "4 star" in lower_fb:
                hotel_category = "4-Star"
            elif "3-star" in lower_fb or "3 star" in lower_fb:
                hotel_category = "3-Star"
            if "sedan" in lower_fb:
                vehicle_type = "Sedan"
            elif "suv" in lower_fb:
                vehicle_type = "SUV"
            elif "tempo" in lower_fb:
                vehicle_type = "Tempo Traveller"

        plan: list[dict[str, Any]] = [
            {
                "step": 1,
                "tool": "search_hotel_rates",
                "args": {
                    "destination": dest,
                    "check_in": start_date,
                    "check_out": end_date,
                    "adults": adults,
                    "children": children,
                    "hotel_category": hotel_category,
                    "currency": str(trip.get("currency") or "INR"),
                },
                "purpose": "Retrieve active hotel rates matching destination, dates, and occupancy.",
            },
            {
                "step": 2,
                "tool": "search_transport_rates",
                "args": {
                    "destination": dest,
                    "travellers": travellers,
                    "start_date": start_date,
                    "end_date": end_date,
                    "vehicle_type": vehicle_type,
                    "ac_required": ac_required,
                    "duration_days": duration_days,
                    "currency": str(trip.get("currency") or "INR"),
                },
                "purpose": "Retrieve active transport rates with sufficient seating capacity.",
            },
            {
                "step": 3,
                "tool": "get_sightseeing_info",
                "args": {
                    "destination": dest,
                },
                "purpose": "Retrieve synthetic sightseeing attractions for itinerary grounding.",
            },
        ]

        return {
            "plan": plan,
            "current_step": 0,
            "completed_steps": [],
            "workflow_status": "planned",
        }

    # 5. Executor
    def executor_node(state: AgentState) -> dict[str, Any]:
        plan = list(state.get("plan") or [])
        current_step = int(state.get("current_step") or 0)
        steps_taken = int(state.get("execution_steps_taken") or 0)
        max_steps = int(state.get("max_execution_steps") or 12)
        completed = list(state.get("completed_steps") or [])

        if steps_taken >= max_steps:
            err = f"Maximum execution step limit ({max_steps}) reached; stopping safely."
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if current_step >= len(plan):
            return {"workflow_status": "tools_executed"}

        step_def = plan[current_step]
        tool_name = str(step_def.get("tool") or "").strip()
        args = dict(step_def.get("args") or {})

        if tool_name not in ALLOWED_PLAN_TOOLS or tool_name not in SAFE_TOOL_ALLOWLIST:
            err = f"Disallowed tool '{tool_name}' in execution plan."
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        d_dir = _data_dir()
        try:
            if tool_name == "search_hotel_rates":
                result = search_hotel_rates_data(data_dir=d_dir, **args)
                if result.get("status") == "error":
                    err = f"Hotel search failed: {result.get('error') or result.get('message')}"
                    return {
                        "errors": _append_error(state, err),
                        "last_error": err,
                        "execution_steps_taken": steps_taken + 1,
                        "workflow_status": "error",
                    }
                completed.append(f"search_hotel_rates:{result.get('status')}")
                return {
                    "hotel_options": list(result.get("results") or []),
                    "destination_id": result.get("destination_id") or state.get("destination_id"),
                    "current_step": current_step + 1,
                    "completed_steps": completed,
                    "execution_steps_taken": steps_taken + 1,
                    "workflow_status": "executing",
                }

            if tool_name == "search_transport_rates":
                result = search_transport_rates_data(data_dir=d_dir, **args)
                if result.get("status") == "error":
                    err = f"Transport search failed: {result.get('error') or result.get('message')}"
                    return {
                        "errors": _append_error(state, err),
                        "last_error": err,
                        "execution_steps_taken": steps_taken + 1,
                        "workflow_status": "error",
                    }
                completed.append(f"search_transport_rates:{result.get('status')}")
                return {
                    "transport_options": list(result.get("results") or []),
                    "destination_id": result.get("destination_id") or state.get("destination_id"),
                    "current_step": current_step + 1,
                    "completed_steps": completed,
                    "execution_steps_taken": steps_taken + 1,
                    "workflow_status": "executing",
                }

            if tool_name == "get_sightseeing_info":
                result = get_sightseeing_info_data(data_dir=d_dir, **args)
                if result.get("status") == "error":
                    err = f"Sightseeing lookup failed: {result.get('error') or result.get('message')}"
                    return {
                        "errors": _append_error(state, err),
                        "last_error": err,
                        "execution_steps_taken": steps_taken + 1,
                        "workflow_status": "error",
                    }
                completed.append(f"get_sightseeing_info:{result.get('status')}")
                return {
                    "sightseeing_options": list(result.get("results") or []),
                    "destination_id": result.get("destination_id") or state.get("destination_id"),
                    "current_step": current_step + 1,
                    "completed_steps": completed,
                    "execution_steps_taken": steps_taken + 1,
                    "workflow_status": "executing",
                }
        except Exception as exc:
            err = f"Tool '{tool_name}' raised an unexpected error: {exc}"
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "execution_steps_taken": steps_taken + 1,
                "workflow_status": "error",
            }

        return {"current_step": current_step + 1, "execution_steps_taken": steps_taken + 1}

    # 6. Validate tool results
    def validate_tool_results_node(state: AgentState) -> dict[str, Any]:
        hotels = list(state.get("hotel_options") or [])
        transports = list(state.get("transport_options") or [])
        trip = dict(state.get("trip_request") or {})
        duration_days = int(trip.get("duration_days") or 1)

        if state.get("budget_status") == "exceeded_replanning":
            # Keep already-selected cheaper options prepared by budget_validation_node
            if state.get("selected_hotel") and state.get("selected_transport"):
                return {"tool_results_valid": True, "workflow_status": "tools_validated"}

        missing_rates: list[str] = []
        if not hotels:
            missing_rates.append("hotel rates")
        if not transports:
            missing_rates.append("transport rates")

        if missing_rates:
            err = f"Missing mandatory catalog data: {', '.join(missing_rates)}. Cannot fabricate rates."
            retry_count = int(state.get("retry_count") or 0)
            max_retries = int(state.get("max_retries") or 2)
            if not state.get("relax_preferences") and retry_count < max_retries:
                return {
                    "tool_results_valid": False,
                    "relax_preferences": True,
                    "retry_count": retry_count + 1,
                    "errors": _append_error(state, err + " Retrying with relaxed preferences."),
                    "last_error": err,
                    "workflow_status": "retrying_tools",
                }
            return {
                "tool_results_valid": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        selected_hotel = _select_cheapest_compatible_hotel(hotels)
        selected_transport = _select_cheapest_compatible_transport(transports, duration_days)
        if not selected_hotel or not selected_transport:
            err = "Unable to select valid hotel or transport rate records."
            return {
                "tool_results_valid": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        return {
            "tool_results_valid": True,
            "selected_hotel": selected_hotel,
            "selected_transport": selected_transport,
            "workflow_status": "tools_validated",
        }

    # 7. Finalize itinerary
    def finalize_itinerary_node(state: AgentState) -> dict[str, Any]:
        trip = dict(state.get("trip_request") or {})
        sightseeing = list(state.get("sightseeing_options") or [])
        model = _get_model()

        # Use deterministic grounded itinerary builder for OfflineLLM,
        # or structured LLM planning with safe deterministic fallback for live LLM.
        itinerary_dicts: list[dict[str, Any]] | None = None
        if not getattr(model, "is_offline", False):
            try:
                prompt = load_itinerary_planner_prompt()
                user_payload = json.dumps(
                    {
                        "trip_request": trip,
                        "sightseeing_options": sightseeing,
                        "revision_feedback": state.get("revision_feedback"),
                    },
                    ensure_ascii=False,
                )
                plan_obj: ItineraryPlan = extract_structured_output(
                    model,
                    ItineraryPlan,
                    [SystemMessage(content=prompt), HumanMessage(content=user_payload)],
                )
                # Ensure all referenced attraction IDs are from retrieved catalog data
                allowed_ids = {str(a.get("attraction_id")) for a in sightseeing if a.get("attraction_id")}
                if all(set(d.attraction_ids).issubset(allowed_ids) for d in plan_obj.days):
                    itinerary_dicts = [
                        {
                            "day_number": d.day_number,
                            "travel_date": d.travel_date.isoformat() if d.travel_date else None,
                            "title": d.title,
                            "activity_name": f"{d.title}: " + "; ".join(d.activities),
                            "activities": d.activities,
                            "attraction_ids": d.attraction_ids,
                            "transport_required": d.transport_required,
                            "notes": d.notes or "",
                        }
                        for d in plan_obj.days
                    ]
            except Exception:
                itinerary_dicts = None

        if itinerary_dicts is None:
            itinerary_dicts = _build_deterministic_itinerary(trip, sightseeing)

        return {
            "itinerary": itinerary_dicts,
            "workflow_status": "itinerary_finalized",
        }

    # 8. Calculate package price (STRICTLY deterministic Python Decimal engine)
    def calculate_price_node(state: AgentState) -> dict[str, Any]:
        trip = dict(state.get("trip_request") or {})
        hotel = state.get("selected_hotel")
        transport = state.get("selected_transport")
        if not hotel or not transport:
            err = "Cannot calculate package price without selected hotel and transport rates."
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        attraction_ids = [
            str(a["attraction_id"])
            for a in (state.get("sightseeing_options") or [])
            if a.get("attraction_id")
        ]
        # Respect itinerary attraction IDs if present
        itin_att_ids: list[str] = []
        for day in state.get("itinerary") or []:
            for aid in day.get("attraction_ids") or []:
                if aid and aid not in itin_att_ids:
                    itin_att_ids.append(str(aid))
        used_attractions = itin_att_ids if itin_att_ids else attraction_ids

        result = calc_package_price_data(
            hotel_rate_id=str(hotel["hotel_rate_id"]),
            transport_rate_id=str(transport["transport_rate_id"]),
            rule_id=str(state.get("pricing_rule_id") or DEFAULT_PRICING_RULE_ID),
            rooms=int(hotel["required_rooms"]),
            nights=int(trip["nights"]),
            transport_days=int(trip["duration_days"]),
            adults=int(trip["adults"]),
            children=int(trip.get("children") or 0),
            attraction_ids=used_attractions,
            travel_date=str(trip["start_date"]),
            currency=str(trip.get("currency") or "INR"),
            data_dir=_data_dir(),
        )
        if result.get("status") != "ok" or not result.get("pricing_breakdown"):
            err = f"Price calculation failed: {result.get('error') or result.get('message')}"
            auditor.record(
                "pricing_validation_failed",
                "blocked",
                "CALC_FAILED",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                quote_version=state.get("quote_version"),
            )
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        # Day 11 independent deterministic integrity check on calculated breakdown
        breakdown_errors = validate_pricing_breakdown(result["pricing_breakdown"])
        if breakdown_errors:
            err = "Pricing integrity check failed: " + " ".join(breakdown_errors)
            auditor.record(
                "pricing_validation_failed",
                "blocked",
                "BREAKDOWN_INTEGRITY_ERROR",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                quote_version=state.get("quote_version"),
            )
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        return {
            "pricing_breakdown": result["pricing_breakdown"],
            "workflow_status": "priced",
        }

    # 9. Budget validation
    def budget_validation_node(state: AgentState) -> dict[str, Any]:
        trip = dict(state.get("trip_request") or {})
        pricing = dict(state.get("pricing_breakdown") or {})
        total_price = Decimal(str(pricing["total_price"]))
        raw_budget = trip.get("budget")

        if raw_budget is None:
            return {
                "budget_exceeded": False,
                "budget_status": "no_budget_specified",
                "budget_summary": {
                    "total_price": str(total_price),
                    "customer_budget": None,
                    "remaining_budget": None,
                    "currency": pricing.get("currency", "INR"),
                },
                "workflow_status": "budget_ok",
            }

        budget = Decimal(str(raw_budget))
        diff = budget - total_price
        if total_price <= budget:
            return {
                "budget_exceeded": False,
                "budget_status": "within_budget",
                "budget_summary": {
                    "total_price": str(total_price),
                    "customer_budget": str(budget),
                    "remaining_budget": f"{diff:.2f}",
                    "currency": pricing.get("currency", "INR"),
                },
                "workflow_status": "budget_ok",
            }

        # Budget exceeded: check for cheaper alternatives within bounded retry limit
        retry_count = int(state.get("retry_count") or 0)
        max_retries = int(state.get("max_retries") or 2)
        duration_days = int(trip.get("duration_days") or 1)
        cheaper_hotel = _select_cheapest_compatible_hotel(
            list(state.get("hotel_options") or []),
            state.get("selected_hotel"),
        )
        cheaper_transport = _select_cheapest_compatible_transport(
            list(state.get("transport_options") or []),
            duration_days,
            state.get("selected_transport"),
        )

        budget_summary = {
            "total_price": str(total_price),
            "customer_budget": str(budget),
            "exceeded_by": f"{(total_price - budget):.2f}",
            "currency": pricing.get("currency", "INR"),
        }

        if retry_count < max_retries and (cheaper_hotel or cheaper_transport):
            return {
                "budget_exceeded": True,
                "budget_status": "exceeded_replanning",
                "budget_summary": budget_summary,
                "selected_hotel": cheaper_hotel or state.get("selected_hotel"),
                "selected_transport": cheaper_transport or state.get("selected_transport"),
                "retry_count": retry_count + 1,
                "workflow_status": "replanning_budget",
            }

        # Try relaxing hotel/transport category preferences once if not yet relaxed
        if retry_count < max_retries and not state.get("relax_preferences"):
            return {
                "budget_exceeded": True,
                "budget_status": "exceeded_replanning",
                "budget_summary": budget_summary,
                "relax_preferences": True,
                "retry_count": retry_count + 1,
                "workflow_status": "replanning_budget",
            }

        err = (
            f"Package price ({pricing.get('currency', 'INR')} {total_price:.2f}) exceeds "
            f"customer budget ({pricing.get('currency', 'INR')} {budget:.2f}) by "
            f"{pricing.get('currency', 'INR')} {(total_price - budget):.2f}. "
            "No cheaper compatible option is available within the retry limit."
        )
        return {
            "budget_exceeded": True,
            "budget_status": "exceeded_no_alternatives",
            "budget_summary": budget_summary,
            "errors": _append_error(state, err),
            "last_error": err,
            "workflow_status": "error",
        }

    # 10. Generate PDF
    def generate_pdf_node(state: AgentState) -> dict[str, Any]:
        trip = dict(state.get("trip_request") or {})
        hotel = dict(state.get("selected_hotel") or {})
        transport = dict(state.get("selected_transport") or {})
        pricing = dict(state.get("pricing_breakdown") or {})
        quote_id = str(state.get("quote_id") or "QTE001")
        quote_version = int(state.get("quote_version") or 1)
        recipient_id = str(state.get("recipient_id") or "SYNTHETIC_RECIPIENT_001")

        hotel_payload = dict(hotel)
        hotel_payload["rooms"] = hotel.get("required_rooms", 1)
        hotel_payload["nights"] = trip.get("nights", 1)

        transport_payload = dict(transport)
        transport_payload["days"] = trip.get("duration_days", 1)

        quotation = {
            "quote_id": quote_id,
            "quote_version": quote_version,
            "quote_status": "Draft",
            "request_id": state.get("request_id"),
            "destination": trip.get("destination"),
            "start_date": trip.get("start_date"),
            "end_date": trip.get("end_date"),
            "adults": int(trip["adults"]),
            "children": int(trip.get("children") or 0),
            "special_requirements": trip.get("special_requirements"),
            "hotel": hotel_payload,
            "transport": transport_payload,
            "sightseeing": list(state.get("sightseeing_options") or []),
            "itinerary": list(state.get("itinerary") or []),
            "pricing_breakdown": pricing,
            "currency": pricing.get("currency", "INR"),
        }

        pdf_res = generate_quote_pdf_data(quotation=quotation, output_dir=output_dir)
        if pdf_res.get("status") != "ok" or not pdf_res.get("pdf_path"):
            err = f"PDF generation failed: {pdf_res.get('error') or pdf_res.get('message')}"
            return {
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        action_id = make_action_id(
            "send_message",
            quote_id,
            quote_version,
            thread_id=state.get("thread_id"),
            recipient_id=recipient_id,
        )
        pending_action = {
            "name": "send_message",
            "action_id": action_id,
            "quote_id": quote_id,
            "quote_version": quote_version,
            "recipient_id": recipient_id,
            "pdf_path": pdf_res["pdf_path"],
            "requested_action": "send_message",
            "amount": pricing.get("total_price"),
            "currency": pricing.get("currency", "INR"),
        }
        return {
            "pdf_path": pdf_res["pdf_path"],
            "quote_status": "Pending Approval",
            "pending_action": pending_action,
            "action_id": action_id,
            "approval_status": "pending",
            "approved": False,
            "approval_verified": False,
            "workflow_status": "awaiting_approval",
        }

    # 11. Human approval interrupt
    def human_approval_node(state: AgentState) -> dict[str, Any]:
        quote_id = str(state.get("quote_id") or "")
        quote_version = int(state.get("quote_version") or 1)
        recipient_id = str(state.get("recipient_id") or "")
        pdf_path = str(state.get("pdf_path") or "")
        pricing = dict(state.get("pricing_breakdown") or {})

        action_id = state.get("action_id") or make_action_id(
            "send_message",
            quote_id,
            quote_version,
            thread_id=state.get("thread_id"),
            recipient_id=recipient_id,
        )
        review_payload = {
            "type": "human_approval_required",
            "quote_id": quote_id,
            "quote_version": quote_version,
            "action_id": action_id,
            "customer_requirements": dict(state.get("trip_request") or {}),
            "selected_hotel": state.get("selected_hotel"),
            "selected_transport": state.get("selected_transport"),
            "itinerary": list(state.get("itinerary") or []),
            "pricing_breakdown": pricing,
            "budget_summary": state.get("budget_summary"),
            "pdf_path": pdf_path,
            "recipient_id": recipient_id,
            "requested_action": "send_message",
            "allowed_decisions": ["approve", "revise", "reject"],
            "notice": (
                "No external message will be sent without trusted human approval. "
                "Payment links and external calendar events require separate authorization."
            ),
        }

        auditor.record(
            "approval_requested",
            "recorded",
            "AWAITING_HUMAN_APPROVAL",
            thread_id=state.get("thread_id"),
            request_id=state.get("request_id"),
            quote_id=quote_id,
            quote_version=quote_version,
            action_type="send_message",
            action_id=action_id,
        )

        raw_decision = interrupt(review_payload)

        if isinstance(raw_decision, str):
            decision = raw_decision.strip().lower()
            approved_by = "trusted_reviewer"
            feedback = ""
        elif isinstance(raw_decision, dict):
            decision = str(raw_decision.get("decision") or "").strip().lower()
            approved_by = str(raw_decision.get("approved_by") or "trusted_reviewer").strip()
            feedback = str(raw_decision.get("feedback") or raw_decision.get("reason") or "").strip()
        else:
            decision = "reject"
            approved_by = "system"
            feedback = "Invalid approval decision payload."

        if decision in {"approve", "approved"}:
            now_iso = datetime.now(timezone.utc).isoformat()
            doc_hash = compute_sha256(Path(pdf_path)) if pdf_path and Path(pdf_path).is_file() else None
            registry.record(
                ApprovalRecord(
                    quote_id=quote_id,
                    approved_version=quote_version,
                    status="Approved",
                    recipient_id=recipient_id,
                    pdf_path=pdf_path,
                    approved_by=approved_by,
                    approved_at=now_iso,
                    total_price=str(pricing.get("total_price", "")),
                    currency=str(pricing.get("currency", "INR")),
                    payment_approved=False,
                    calendar_approved=False,
                    document_sha256=doc_hash,
                    thread_id=state.get("thread_id"),
                    action_id=action_id,
                    action_type="send_message",
                )
            )
            auditor.record(
                "approval_granted",
                "allowed",
                "HUMAN_APPROVED_MESSAGING",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=quote_id,
                quote_version=quote_version,
                action_type="send_message",
                action_id=action_id,
                actor=approved_by,
            )
            return {
                "approved": True,
                "approval_status": "approved",
                "approved_by": approved_by,
                "approved_at": now_iso,
                "approved_version": quote_version,
                "approval_verified": False,
                "action_id": action_id,
                "quote_status": "Approved",
                "workflow_status": "approval_received",
            }

        if decision in {"revise", "revision", "revision_requested"}:
            # Invalidate any previous approval in the trusted registry and state
            registry.invalidate(quote_id, reason=feedback or "Revision requested by reviewer.")
            registry.record(
                ApprovalRecord(
                    quote_id=quote_id,
                    approved_version=quote_version,
                    status="Pending Approval",
                    recipient_id=recipient_id,
                    pdf_path="",
                    approved_by=approved_by,
                    payment_approved=False,
                    calendar_approved=False,
                    thread_id=state.get("thread_id"),
                    action_id=action_id,
                    action_type="send_message",
                    invalidated=True,
                    invalidated_reason=feedback or "Revision requested by reviewer.",
                )
            )
            auditor.record(
                "approval_invalidated",
                "recorded",
                "REVISION_REQUESTED",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=quote_id,
                quote_version=quote_version,
                action_type="send_message",
                action_id=action_id,
                actor=approved_by,
            )
            return {
                "approved": False,
                "approval_status": "revision_requested",
                "approved_by": None,
                "approved_at": None,
                "approved_version": None,
                "approval_verified": False,
                "pending_action": None,
                "action_id": None,
                "pdf_path": None,
                "quote_version": quote_version + 1,
                "quote_status": "Draft",
                "revision_feedback": feedback or "Revision requested by reviewer.",
                "plan": [],
                "current_step": 0,
                "completed_steps": [],
                "workflow_status": "revising",
            }

        # Default: reject safely without external actions
        registry.record(
            ApprovalRecord(
                quote_id=quote_id,
                approved_version=quote_version,
                status="Rejected",
                recipient_id=recipient_id,
                pdf_path=pdf_path,
                approved_by=approved_by,
                payment_approved=False,
                calendar_approved=False,
                thread_id=state.get("thread_id"),
                action_id=action_id,
                action_type="send_message",
            )
        )
        auditor.record(
            "approval_rejected",
            "blocked",
            "HUMAN_REJECTED",
            thread_id=state.get("thread_id"),
            request_id=state.get("request_id"),
            quote_id=quote_id,
            quote_version=quote_version,
            action_type="send_message",
            action_id=action_id,
            actor=approved_by,
        )
        return {
            "approved": False,
            "approval_status": "rejected",
            "approved_by": approved_by,
            "approved_version": None,
            "approval_verified": False,
            "pending_action": None,
            "quote_status": "Rejected",
            "revision_feedback": feedback or "Quotation rejected by reviewer.",
            "workflow_status": "rejected",
        }

    # 12. Verify trusted approval
    def verify_approval_node(state: AgentState) -> dict[str, Any]:
        quote_id = str(state.get("quote_id") or "")
        quote_version = int(state.get("quote_version") or 1)
        recipient_id = str(state.get("recipient_id") or "")
        pdf_path = str(state.get("pdf_path") or "")
        pending = dict(state.get("pending_action") or {})

        if pending.get("requested_action") != "send_message":
            err = "Approval verification failed: unauthorized or missing requested_action."
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if not state.get("approved") or state.get("approved_version") != quote_version:
            err = "Approval verification failed: state approval does not match current quotation version."
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        record = registry.get(quote_id)
        if record is None or record.invalidated or record.status.strip().lower() != "approved":
            err = f"Approval verification failed: no trusted approval record for '{quote_id}'."
            auditor.record(
                "unauthorized_action_blocked",
                "blocked",
                "NO_VALID_APPROVAL",
                thread_id=state.get("thread_id"),
                quote_id=quote_id,
                quote_version=quote_version,
                action_type="send_message",
            )
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if is_approval_expired(record):
            err = f"Approval verification failed: approval for '{quote_id}' has expired."
            auditor.record(
                "unauthorized_action_blocked",
                "blocked",
                "APPROVAL_EXPIRED",
                thread_id=state.get("thread_id"),
                quote_id=quote_id,
                quote_version=quote_version,
                action_type="send_message",
            )
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if record.thread_id and state.get("thread_id") and record.thread_id != state.get("thread_id"):
            err = "Approval verification failed: thread mismatch."
            auditor.record(
                "unauthorized_action_blocked",
                "blocked",
                "THREAD_MISMATCH",
                thread_id=state.get("thread_id"),
                quote_id=quote_id,
                quote_version=quote_version,
                action_type="send_message",
            )
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if record.approved_version != quote_version:
            err = (
                f"Approval verification failed: stale approval v{record.approved_version} "
                f"for quotation v{quote_version}."
            )
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if record.recipient_id.strip() != recipient_id.strip():
            err = "Approval verification failed: recipient mismatch."
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if not pdf_path or not Path(pdf_path).is_file():
            err = "Approval verification failed: approved quotation PDF file is missing."
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        if Path(record.pdf_path).resolve() != Path(pdf_path).resolve():
            err = "Approval verification failed: PDF path does not match approved document."
            return {
                "approval_verified": False,
                "errors": _append_error(state, err),
                "last_error": err,
                "workflow_status": "error",
            }

        return {
            "approval_verified": True,
            "workflow_status": "approval_verified",
        }

    # 13. Send approved quotation (mock provider + idempotency store)
    def send_quotation_node(state: AgentState) -> dict[str, Any]:
        if state.get("delivery_status") == "sent" and state.get("delivery_reference"):
            return {
                "delivery_status": "duplicate_prevented",
                "pending_action": None,
                "workflow_status": "completed",
            }

        quote_id = str(state.get("quote_id") or "")
        quote_version = int(state.get("quote_version") or 1)
        recipient_id = str(state.get("recipient_id") or "")
        pdf_path = str(state.get("pdf_path") or "")
        pricing = dict(state.get("pricing_breakdown") or {})
        total = pricing.get("total_price", "")
        currency = pricing.get("currency", "INR")
        message_text = (
            f"Your approved travel quotation {quote_id} (v{quote_version}) "
            f"totaling {currency} {total} is ready. Synthetic data notice applies."
        )

        delivery = send_quotation_message(
            quote_id=quote_id,
            quote_version=quote_version,
            recipient_id=recipient_id,
            pdf_path=pdf_path,
            message_text=message_text,
            approval_registry=registry,
            delivery_store=store,
            provider=messaging_provider,
            thread_id=state.get("thread_id"),
            action_id=state.get("action_id"),
            audit_logger=auditor,
        )

        status = str(delivery.get("status") or "failed")
        if status in {"sent", "duplicate_prevented"}:
            return {
                "delivery_status": status,
                "delivery_reference": delivery.get("message_id"),
                "delivery_result": delivery,
                "pending_action": None,
                "quote_status": "Sent",
                "workflow_status": "completed",
            }

        err = f"Quotation delivery blocked/failed: {delivery.get('error') or delivery.get('message')}"
        return {
            "delivery_status": status,
            "delivery_result": delivery,
            "pending_action": None,
            "errors": _append_error(state, err),
            "last_error": err,
            "workflow_status": "error",
        }

    # 14. Final response
    def final_response_node(state: AgentState) -> dict[str, Any]:
        quote_id = state.get("quote_id", "")
        quote_version = state.get("quote_version", 1)
        pricing = state.get("pricing_breakdown") or {}
        currency = pricing.get("currency", "INR")
        total = pricing.get("total_price")

        if state.get("workflow_status") == "rejected" or state.get("approval_status") == "rejected":
            summary = (
                f"Quotation {quote_id} (v{quote_version}) was rejected. "
                "No external message was sent."
            )
            status_label = "Rejected"
            warnings = [state.get("revision_feedback") or "Rejected by human reviewer."]
        elif state.get("workflow_status") == "error":
            summary = (
                f"Unable to complete quotation {quote_id} (v{quote_version}): "
                f"{state.get('last_error') or 'An error occurred.'}"
            )
            status_label = "Error"
            warnings = list(state.get("errors") or [])
        elif state.get("delivery_status") in {"sent", "duplicate_prevented"}:
            ref = state.get("delivery_reference") or "N/A"
            note = " (duplicate prevented)" if state.get("delivery_status") == "duplicate_prevented" else ""
            summary = (
                f"Approved quotation {quote_id} (v{quote_version}) totaling {currency} {total} "
                f"has been delivered via mock messaging{note} (ref: {ref}). "
                f"PDF: {state.get('pdf_path')}."
            )
            status_label = "Sent"
            warnings = []
        else:
            summary = f"Quotation {quote_id} (v{quote_version}) status: {state.get('quote_status', 'Draft')}."
            status_label = "Draft"
            warnings = []

        resp = AgentResponse(
            summary=summary,
            status=status_label,  # type: ignore[arg-type]
            missing_fields=list(state.get("missing_fields") or []),
            warnings=warnings,
            requires_human_approval=status_label not in {"Sent", "Rejected", "Error"},
        )
        final_text = resp.summary
        if state.get("retrieval_status") == "ok" and state.get("retrieved_documents"):
            policy_note = _format_grounded_rag_answer(
                str(state.get("retrieval_query") or ""),
                str(state.get("retrieval_status") or "ok"),
                list(state.get("retrieved_documents") or []),
            )
            final_text = f"{resp.summary}\n\n{policy_note}"
        return {
            "final_response": final_text,
            "messages": [AIMessage(content=final_text)],
            "workflow_status": state.get("workflow_status") if state.get("workflow_status") in {"rejected", "error"} else "completed",
        }

    # 15. Error handler
    def error_handler_node(state: AgentState) -> dict[str, Any]:
        err = state.get("last_error") or "An unexpected workflow error occurred."
        return {
            "pending_action": None,
            "quote_status": "Error",
            "workflow_status": "error",
            "last_error": err,
        }

    # Day 11 Output validation guardrail node
    def validate_output_node(state: AgentState) -> dict[str, Any]:
        raw_response = str(state.get("final_response") or "").strip()
        is_valid, safe_text, issues = validate_output_response(raw_response, state)
        if not is_valid:
            auditor.record(
                "output_corrected",
                "corrected",
                "OUTPUT_GUARDRAIL_CORRECTION",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                quote_version=state.get("quote_version"),
                details={"issues": issues},
            )
            return {
                "final_response": safe_text,
                "messages": [AIMessage(content=safe_text)],
                "output_validated": True,
                "guardrail_issues": issues,
            }
        return {
            "output_validated": True,
            "guardrail_issues": [],
        }

    return {
        "classify_intent_node": classify_intent_node,
        "retrieve_documents_node": retrieve_documents_node,
        "grounded_policy_response_node": grounded_policy_response_node,
        "parse_trip_request_node": parse_trip_request_node,
        "validate_request_node": validate_request_node,
        "clarification_node": clarification_node,
        "planner_node": planner_node,
        "executor_node": executor_node,
        "validate_tool_results_node": validate_tool_results_node,
        "finalize_itinerary_node": finalize_itinerary_node,
        "calculate_price_node": calculate_price_node,
        "budget_validation_node": budget_validation_node,
        "generate_pdf_node": generate_pdf_node,
        "human_approval_node": human_approval_node,
        "verify_approval_node": verify_approval_node,
        "send_quotation_node": send_quotation_node,
        "final_response_node": final_response_node,
        "error_handler_node": error_handler_node,
        "validate_output_node": validate_output_node,
    }


__all__ = ["ALLOWED_PLAN_TOOLS", "_build_workflow_nodes", "classify_user_intent"]
