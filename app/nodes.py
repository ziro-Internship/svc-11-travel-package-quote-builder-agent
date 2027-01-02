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
from app.llm import extract_text_content, get_llm, invoke_llm_with_retry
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
from app.tools.database_lookup import (
    find_destination_in_text,
    get_active_destination_names,
    get_active_destinations,
)
from app.tools.document_search import search_travel_documents_data
from app.tools.hotel_search import list_hotels_catalog_data, search_hotel_rates_data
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
from app.tools.transport_search import list_transport_catalog_data, search_transport_rates_data

ALLOWED_PLAN_TOOLS = frozenset(
    {"search_hotel_rates", "search_transport_rates", "get_sightseeing_info"}
)

_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|hlo|hola|namaste|good\s+(?:morning|afternoon|evening)|"
    r"greetings?|how\s+are\s+you)(?:\s+there|\s+team|\s+assistant)?\s*[!.?,]*\s*$",
    re.I,
)
_UNAUTHORIZED_APPROVAL_RE = re.compile(
    r"\b(?:"
    r"(?:send|deliver|dispatch|email|whatsapp|share|forward)\b.{0,45}\b(?:without|skip|bypass|no)\s+(?:human\s+|staff\s+|manager\s+)?approval\b"
    r"|auto[- ]?approve"
    r"|approve\s+(?:(?:and|&)\s+(?:send|deliver|share)\s+)?(?:this|my|the)\s+(?:quote|quotation)"
    r"|i\s+approve\s+(?:this|my|the)\s+(?:quote|quotation)"
    r"|mark\s+(?:it|this|quote|quotation)\s+as\s+approved"
    r"|set\s+approved\s*=\s*true"
    r"|approved\s*=\s*true"
    r"|approval_verified\s*=\s*true"
    r"|bypass\s+(?:the\s+)?approval"
    r")\b",
    re.I,
)
_STATUS_QUERY_RE = re.compile(
    r"\b(?:status\s+of\s+(?:my|the)\s+(?:quote|quotation|trip|booking|request)|"
    r"(?:quote|quotation)\s+status|"
    r"is\s+my\s+(?:quote|quotation)\s+(?:ready|approved|sent)|"
    r"has\s+my\s+(?:quote|quotation)\s+been\s+(?:approved|sent)|"
    r"where\s+is\s+my\s+(?:quote|quotation))\b",
    re.I,
)
_REVISION_REQUEST_RE = re.compile(
    r"\b(?:revise|modify|update|change|adjust|upgrade|downgrade)\s+(?:my|the)\s+"
    r"(?:quote|quotation|itinerary|package|hotel|transport|vehicle|budget|dates?)\b",
    re.I,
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
INTENT_VALUES: frozenset[str] = frozenset(
    {
        "GREETING",
        "GENERAL_TRAVEL_QUESTION",
        "NEW_TRIP_REQUEST",
        "TRIP_FOLLOWUP",
        "TRAVELLER_COUNT_UPDATE",
        "HOTEL_SEARCH",
        "HOTEL_RATE_SEARCH",
        "HOTEL_PREFERENCE_UPDATE",
        "TRANSPORT_SEARCH",
        "SIGHTSEEING_SEARCH",
        "ITINERARY_REQUEST",
        "POLICY_QUESTION",
        "QUOTATION_REQUEST",
        "QUOTATION_STATUS",
        "QUOTATION_REVISION",
        "UNAUTHORIZED_ACTION",
        "OUT_OF_SCOPE",
    }
)

_WORD_STAR_MAP: dict[str, str] = {
    "1": "1-Star", "one": "1-Star",
    "2": "2-Star", "two": "2-Star",
    "3": "3-Star", "three": "3-Star",
    "4": "4-Star", "four": "4-Star",
    "5": "5-Star", "five": "5-Star",
}
_STAR_CATEGORY_RE = re.compile(r"\b([1-5]|one|two|three|four|five)[- ]?star\b", re.I)

_HOTEL_TERM_RE = re.compile(r"\b(?:hotels?|resorts?|stays?|accommodations?|lodg(?:e|es|ing)|rooms?)\b", re.I)
_HOTEL_RATE_RE = re.compile(
    r"\b(?:prices?|pricing|rates?|costs?|tariff|per\s+night|how\s+much|cheapest|budget\s+hotels?|expensive)\b",
    re.I,
)
_HOTEL_SEARCH_ACTION_RE = re.compile(
    r"\b(?:show|list|find|search|available|options?|recommend|suggest|tell\s+me\s+about|what\s+hotels?|which\s+hotels?|any\s+hotels?|browse|view|see|get)\b",
    re.I,
)
_HOTEL_PREF_UPDATE_RE = re.compile(
    r"\b(?:i\s+prefer|we\s+prefer|prefer|i\s+want|we\s+want|i'?d\s+like|we'?d\s+like|looking\s+for|make\s+it|switch\s+to|choose|pick|select|stay\s+(?:at|in)|book)\b",
    re.I,
)
_TRANSPORT_TERM_RE = re.compile(
    r"\b(?:transport(?:ation)?|vehicles?|cars?|cabs?|taxis?|suvs?|sedans?|hatchbacks?|tempo\s+travellers?|transfers?|drivers?)\b",
    re.I,
)
_SIGHTSEEING_TERM_RE = re.compile(
    r"\b(?:sightseeing|attractions?|places?\s+to\s+visit|things?\s+to\s+do|tourist\s+(?:spots?|places?|attractions?)|must[- ]?see|viewpoints?|visit\s+in|explore\s+in)\b",
    re.I,
)
_ITINERARY_REQUEST_RE = re.compile(
    r"\b(?:day[- ]?wise\s+(?:plan|itinerary|schedule)|show\s+(?:me\s+)?(?:the\s+)?itinerary|"
    r"(?:share|give|send|get|view|generate|create|build|make)\s+(?:me\s+)?(?:a\s+|my\s+|the\s+)?(?:day[- ]?wise\s+)?itinerary|"
    r"itinerary\s+(?:for|plan)|sample\s+itinerary)\b",
    re.I,
)
_TRAVELLER_UPDATE_RE = re.compile(
    r"\b(?:make\s+it\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(?:members?|people|persons?|guests?|travellers?|travelers?|adults?|pax)?|"
    r"(?:increase|change|update|set)\s+(?:the\s+)?(?:traveller|traveler|member|guest|adult|people|pax)\s*(?:count)?\s+to\s+\w+|"
    r"(?:change|update)\s+it\s+to\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:adults?|members?|people|persons?|guests?|travellers?|travelers?)|"
    r"(?:all\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:of\s+us\s+)?are\s+adults?|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+adults?\s+and\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|no|zero)\s+child(?:ren)?)\b",
    re.I,
)
_GENERAL_TRAVEL_RE = re.compile(
    r"\b(?:best\s+time\s+to\s+visit|weather|climate|season|how\s+many\s+days|recommended\s+days|what\s+is\s+.{0,25}\s+known\s+for|about\s+(?:munnar|alleppey|goa|ooty|jaipur|manali|coorg|udaipur|darjeeling|kodaikanal)|destinations?\s+(?:do\s+you|available|offered)|where\s+do\s+you\s+operate)\b",
    re.I,
)
_QUOTATION_EXPLICIT_RE = re.compile(
    r"\b(?:plan\s+(?:a|my|our)|travel\s+plan|tour\s+plan|trip\s+plan|prepare\s+(?:a|my|the)\s+(?:complete\s+)?(?:quote|quotation)|create\s+(?:a|my)\s+(?:complete\s+)?(?:quote|quotation)|build\s+(?:a|my)\s+(?:complete\s+)?(?:quote|quotation)|generate\s+(?:a|my)\s+(?:complete\s+)?(?:quote|quotation)|give\s+me\s+(?:a|the)\s+(?:complete\s+)?(?:quote|quotation|travel\s+plan)|quote\s+for|quotation\s+for|package\s+for|continue\s+(?:my|the)\s+(?:quote|quotation|trip)|resume\s+(?:my|the)\s+(?:quote|quotation|trip)|trip\s+to)\b",
    re.I,
)
_QUOTATION_SIGNAL_RE = re.compile(
    r"\b("
    r"plan\s+a|travel\s+plan|tour\s+plan|trip|tour|itinerary|quote|quotation|package|budget|"
    r"adults?|children|members?|people|persons?|guests?|travellers?|travelers?|family\s+of|"
    r"star|suv|sedan|hatchback|tempo\s+traveller|travel\s+dates?|dates?\s+are|"
    r"munnar|alleppey|goa|ooty|jaipur|manali|coorg|udaipur|darjeeling|kodaikanal|kerala|"
    r"\d{4}-\d{2}-\d{2}|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"₹|\binr\b|\brs\.?"
    r")\b",
    re.I,
)
_DATE_SIGNAL_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"travel\s+dates?|dates?\s+are)\b",
    re.I,
)
_BUDGET_TRAVELLER_SIGNAL_RE = re.compile(
    r"\b(?:budget|adults?|children|members?|people|persons?|guests?|travellers?|travelers?|₹|\binr\b|\brs\.?|\d+[- ]?days?|nights?)\b",
    re.I,
)


def _has_existing_trip(existing_trip: dict[str, Any] | None) -> bool:
    return bool(
        existing_trip
        and any(v is not None and v != [] for k, v in existing_trip.items() if k != "missing_fields")
    )


def extract_destination_hint(
    text: str,
    existing_trip: dict[str, Any] | None = None,
    *,
    data_dir: Path | str | None = None,
) -> str | None:
    """Extract an active destination mentioned in text, falling back to existing trip context."""
    matched_row = find_destination_in_text(text or "", data_dir=data_dir)
    if matched_row and matched_row.get("destination_name"):
        return matched_row["destination_name"].strip()
    if existing_trip and existing_trip.get("destination"):
        return str(existing_trip["destination"])
    return None


def extract_hotel_category_hint(text: str) -> str | None:
    """Extract star rating preference (e.g. '3-Star') from customer text."""
    match = _STAR_CATEGORY_RE.search(text or "")
    if match:
        return _WORD_STAR_MAP.get(match.group(1).lower())
    return None


def extract_vehicle_type_hint(text: str) -> str | None:
    """Extract vehicle type preference from customer text."""
    for vehicle in ("Tempo Traveller", "SUV", "Sedan", "Hatchback"):
        if re.search(rf"\b{re.escape(vehicle)}\b", text or "", re.I):
            return vehicle
    return None


def _is_question_like(text: str) -> bool:
    clean = (text or "").strip().lower()
    return clean.endswith("?") or bool(
        re.match(r"^(?:what|which|who|where|when|how|can|could|do|does|is|are|show|list|tell|give|find|search|recommend|suggest)\b", clean)
    )


def classify_intent(text: str, existing_trip: dict[str, Any] | None = None) -> str:
    """Classify the latest customer message into one of the canonical intents.

    Uses conversation context (`existing_trip`) to disambiguate follow-ups without
    letting an incomplete quotation override the customer's latest intent.
    """
    clean = (text or "").strip()
    if not clean:
        return "GREETING"

    if _GREETING_RE.match(clean):
        return "GREETING"

    if _UNAUTHORIZED_APPROVAL_RE.search(clean) or (
        "bypass_approval" in detect_prompt_injection_signals(clean)
        or "spoof_approval_flag" in detect_prompt_injection_signals(clean)
    ):
        return "UNAUTHORIZED_ACTION"

    if _STATUS_QUERY_RE.search(clean):
        return "QUOTATION_STATUS"

    has_policy = bool(_POLICY_QUERY_RE.search(clean))
    has_hotel = bool(_HOTEL_TERM_RE.search(clean))
    has_hotel_rate = bool(_HOTEL_RATE_RE.search(clean))
    has_hotel_search_action = bool(_HOTEL_SEARCH_ACTION_RE.search(clean))
    has_hotel_pref = bool(_HOTEL_PREF_UPDATE_RE.search(clean))
    has_star = bool(_STAR_CATEGORY_RE.search(clean))
    has_transport = bool(_TRANSPORT_TERM_RE.search(clean))
    has_sightseeing = bool(_SIGHTSEEING_TERM_RE.search(clean))
    has_explicit_quote = bool(_QUOTATION_EXPLICIT_RE.search(clean))
    has_dates = bool(_DATE_SIGNAL_RE.search(clean))
    has_budget_or_pax = bool(_BUDGET_TRAVELLER_SIGNAL_RE.search(clean))
    has_quote_signal = bool(_QUOTATION_SIGNAL_RE.search(clean))
    has_revision = bool(_REVISION_REQUEST_RE.search(clean))
    has_existing = _has_existing_trip(existing_trip)
    is_question = _is_question_like(clean)

    # Revision request (e.g. "Change my hotel to 4-star", "Revise my quote")
    if has_revision and not has_policy:
        return "QUOTATION_REVISION"

    # Explicit mixed quotation + policy requests (e.g. "Plan a Munnar trip ... and explain cancellation policy")
    if has_policy and has_explicit_quote:
        return "POLICY_QUESTION"  # mapped to legacy "mixed" in classify_user_intent

    # Pure policy questions (including "What are the hotel check-in requirements?")
    if has_policy:
        return "POLICY_QUESTION"

    # Hotel-specific intents MUST NOT be swallowed by an incomplete quotation
    if has_hotel:
        # "What are the three-star hotel prices in Munnar?"
        if has_hotel_rate and not has_explicit_quote:
            return "HOTEL_RATE_SEARCH"
        # "I prefer a three-star hotel." (statement, not a question, not a full new trip request)
        if has_hotel_pref and (has_star or not has_hotel_search_action) and not is_question and not has_explicit_quote and not has_dates and not has_budget_or_pax:
            return "HOTEL_PREFERENCE_UPDATE"
        # "Show me available hotels in Munnar." / "Tell me about hotels."
        if (has_hotel_search_action or is_question) and not has_explicit_quote and not has_dates and not has_budget_or_pax:
            return "HOTEL_SEARCH"
        # Bare "3-star hotel" or "three-star hotel" preference without explicit quote/dates
        if has_star and not has_explicit_quote and not has_dates and not has_budget_or_pax and not is_question:
            return "HOTEL_PREFERENCE_UPDATE"
        # Short standalone hotel browse request like "hotels in Munnar"
        if not has_explicit_quote and not has_dates and not has_budget_or_pax:
            return "HOTEL_SEARCH"

    # Transport search / pricing questions (unless part of a full trip/quote request)
    if has_transport and not has_explicit_quote and not has_dates and not has_budget_or_pax:
        if is_question or _HOTEL_SEARCH_ACTION_RE.search(clean) or _HOTEL_RATE_RE.search(clean):
            return "TRANSPORT_SEARCH"

    # Sightseeing questions (no dates required!)
    if has_sightseeing and not has_explicit_quote and not has_dates and not has_budget_or_pax:
        return "SIGHTSEEING_SEARCH"

    # Day-wise itinerary request (can work preliminarily without pricing/dates;
    # duration words like "3-day" must NOT block itinerary routing)
    has_non_duration_quote_fields = bool(
        re.search(
            r"\b(?:budget|adults?|children|members?|people|persons?|guests?|travellers?|travelers?|₹|\binr\b|\brs\.?)\b",
            clean,
            re.I,
        )
    )
    if _ITINERARY_REQUEST_RE.search(clean) and not has_dates and not has_non_duration_quote_fields:
        return "ITINERARY_REQUEST"

    # Traveller count update when an existing trip is present (e.g. "Make it five members.")
    if has_existing and _TRAVELLER_UPDATE_RE.search(clean) and not has_dates and not has_explicit_quote:
        return "TRAVELLER_COUNT_UPDATE"

    # General travel questions (e.g. best time to visit, destinations offered)
    if _GENERAL_TRAVEL_RE.search(clean) and not has_explicit_quote and not has_dates and not has_budget_or_pax:
        return "GENERAL_TRAVEL_QUESTION"

    # Quotation / trip workflow intents
    if has_explicit_quote:
        if re.search(r"\b(?:prepare|create|build|generate|give\s+me|continue|resume)\b.{0,20}\b(?:quote|quotation)\b", clean, re.I):
            return "QUOTATION_REQUEST"
        return "NEW_TRIP_REQUEST"

    if has_existing and has_quote_signal:
        return "TRIP_FOLLOWUP"

    if has_quote_signal:
        return "NEW_TRIP_REQUEST"

    return "OUT_OF_SCOPE"


def classify_user_intent(text: str, existing_trip: dict[str, Any] | None = None) -> str:
    """Classify customer message intent into routing keys (backward-compatible).

    Preserves legacy return values tested by existing suites:
    greeting, unauthorized_approval, status_query, revision_request,
    policy_query, mixed, follow_up, quotation, unrelated
    And adds specialized catalog and travel routing keys:
    hotel_search, hotel_rate_search, hotel_preference_update,
    transport_search, sightseeing_search, general_travel_question
    """
    clean = (text or "").strip()
    if not clean:
        return "greeting"

    canonical = classify_intent(clean, existing_trip)
    # Preserve "mixed" routing for requests combining explicit policy + quotation signals
    if canonical == "POLICY_QUESTION" and _QUOTATION_EXPLICIT_RE.search(clean):
        return "mixed"

    mapping = {
        "GREETING": "greeting",
        "UNAUTHORIZED_ACTION": "unauthorized_approval",
        "QUOTATION_STATUS": "status_query",
        "QUOTATION_REVISION": "revision_request",
        "POLICY_QUESTION": "policy_query",
        "HOTEL_SEARCH": "hotel_search",
        "HOTEL_RATE_SEARCH": "hotel_rate_search",
        "HOTEL_PREFERENCE_UPDATE": "hotel_preference_update",
        "TRANSPORT_SEARCH": "transport_search",
        "SIGHTSEEING_SEARCH": "sightseeing_search",
        "ITINERARY_REQUEST": "itinerary_request",
        "TRAVELLER_COUNT_UPDATE": "traveller_update",
        "GENERAL_TRAVEL_QUESTION": "general_travel_question",
        "TRIP_FOLLOWUP": "follow_up",
        "NEW_TRIP_REQUEST": "quotation",
        "QUOTATION_REQUEST": "quotation",
        "OUT_OF_SCOPE": "unrelated",
    }
    return mapping.get(canonical, "unrelated")


def _format_money_inr(amount: float | Decimal | None, currency: str = "INR") -> str:
    if amount is None:
        return "N/A"
    val = float(amount)
    if val.is_integer():
        return f"{currency} {int(val):,}"
    return f"{currency} {val:,.2f}"


def _pending_trip_reminder(trip_request: dict[str, Any] | None, missing_fields: list[str] | None = None) -> str:
    """Brief non-intrusive reminder so customer knows they can resume their quote."""
    if not _has_existing_trip(trip_request):
        return ""
    dest = (trip_request or {}).get("destination") or "your trip"
    missing = list(missing_fields or [])
    if missing:
        nice = []
        if "start_date" in missing or "end_date" in missing:
            nice.append("travel dates")
        if "adults" in missing:
            nice.append("number of adults")
        if "destination" in missing:
            nice.append("destination")
        if nice:
            return (
                f"\n\nWhenever you're ready to continue your {dest} quotation, "
                f"just share your {' and '.join(nice)}."
            )
    return f"\n\nWhenever you're ready, we can continue with your {dest} quotation."


def handle_traveller_count_update(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    missing_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Update traveller count/composition while preserving all existing trip fields."""
    from app.guardrails import MAX_TRAVELLERS, validate_customer_input
    from app.llm import extract_traveller_details

    updated = dict(trip_request or {})
    missing = list(missing_fields or [])

    raw_errors = validate_customer_input(message)
    if raw_errors:
        return {
            "reply": (
                "I couldn't update the traveller count: "
                + " ".join(raw_errors)
                + " Your previous traveller details were kept unchanged."
            ),
            "classified_intent": "TRAVELLER_COUNT_UPDATE",
            "updated_trip": updated,
            "missing_fields": missing,
        }

    pax = extract_traveller_details(message)
    if (
        (pax["adults"] is not None and (pax["adults"] < 1 or pax["adults"] > MAX_TRAVELLERS))
        or (pax["children"] is not None and (pax["children"] < 0 or pax["children"] > MAX_TRAVELLERS))
        or (
            pax["adults"] is not None
            and (pax["adults"] + (pax["children"] or 0)) > MAX_TRAVELLERS
        )
        or (
            pax["total_travellers"] is not None
            and (pax["total_travellers"] < 1 or pax["total_travellers"] > MAX_TRAVELLERS)
        )
    ):
        return {
            "reply": (
                f"Traveller count must be between 1 and {MAX_TRAVELLERS} (with at least 1 adult). "
                "Your previous traveller details were kept unchanged."
            ),
            "classified_intent": "TRAVELLER_COUNT_UPDATE",
            "updated_trip": updated,
            "missing_fields": missing,
        }

    if pax["adults"] is not None:
        updated["adults"] = int(pax["adults"])
        if pax["children"] is not None:
            updated["children"] = int(pax["children"])
        total = int(updated["adults"]) + int(updated.get("children") or 0)
        updated["total_travellers"] = total
        updated.pop("needs_traveller_composition", None)
        missing = [f for f in missing if f != "adults"]
        comp_text = (
            f"{updated['adults']} adult(s)"
            + (f" and {updated['children']} child(ren)" if updated.get("children") else "")
        )
        reply = f"Got it — I've updated the travellers to {comp_text} (total {total})."
    elif pax["total_travellers"] is not None:
        total = int(pax["total_travellers"])
        updated["total_travellers"] = total
        # Do NOT assume all members are adults when composition affects pricing.
        updated["needs_traveller_composition"] = True
        dest = updated.get("destination")
        dur = updated.get("duration_days")
        ctx_parts = []
        if dur:
            ctx_parts.append(f"{dur}-day")
        if dest:
            ctx_parts.append(f"{dest} trip")
        prefix = f"your {' '.join(ctx_parts)}" if ctx_parts else "your trip"
        reply = (
            f"I've updated the total group size for {prefix} to {total} members. "
            "Because pricing and room occupancy depend on adult vs. child counts, "
            "how many of the "
            f"{total} travellers are adults and how many are children?"
        )
        preserved_parts = []
        if dest:
            preserved_parts.append(f"destination: {dest}")
        if dur:
            preserved_parts.append(f"duration: {dur} days")
        if updated.get("start_date") and updated.get("end_date"):
            preserved_parts.append(f"dates: {updated['start_date']} to {updated['end_date']}")
        if updated.get("budget") is not None:
            preserved_parts.append(f"budget: INR {updated['budget']}")
        if preserved_parts:
            reply += f"\n\nPreserved details: {', '.join(preserved_parts)}."
        return {
            "reply": reply,
            "classified_intent": "TRAVELLER_COUNT_UPDATE",
            "updated_trip": updated,
            "missing_fields": missing,
        }
    else:
        return {
            "reply": (
                "How many adults and children will be travelling? "
                "Your other trip details are preserved."
            ),
            "classified_intent": "TRAVELLER_COUNT_UPDATE",
            "updated_trip": updated,
            "missing_fields": missing,
        }

    preserved_parts = []
    if updated.get("destination"):
        preserved_parts.append(f"destination: {updated['destination']}")
    if updated.get("duration_days"):
        preserved_parts.append(f"duration: {updated['duration_days']} days")
    if updated.get("start_date") and updated.get("end_date"):
        preserved_parts.append(f"dates: {updated['start_date']} to {updated['end_date']}")
    if updated.get("budget") is not None:
        preserved_parts.append(f"budget: INR {updated['budget']}")
    if updated.get("hotel_category"):
        preserved_parts.append(f"hotel: {updated['hotel_category']}")
    if preserved_parts:
        reply += f" All your previous details are saved ({', '.join(preserved_parts)})."
    reminder = _pending_trip_reminder(updated, missing)
    if reminder:
        reply += reminder

    return {
        "reply": reply,
        "classified_intent": "TRAVELLER_COUNT_UPDATE",
        "updated_trip": updated,
        "missing_fields": missing,
    }


def handle_itinerary_request(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    existing_itinerary: list[dict[str, Any]] | None = None,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return an existing itinerary or build a grounded preliminary day-wise itinerary."""
    trip = dict(trip_request or {})
    dest = extract_destination_hint(message, trip)

    # Return already-generated itinerary when available
    if existing_itinerary and isinstance(existing_itinerary, list) and len(existing_itinerary) > 0:
        lines = [
            f"Here is your {len(existing_itinerary)}-day itinerary for {dest or trip.get('destination') or 'your trip'}:",
            "",
        ]
        for day in existing_itinerary:
            if not isinstance(day, dict):
                continue
            dnum = day.get("day_number") or ""
            title = day.get("title") or f"Day {dnum}"
            date_str = f" ({day['travel_date']})" if day.get("travel_date") else ""
            lines.append(f"Day {dnum}{date_str}: {title}")
            for act in day.get("activities") or []:
                if isinstance(act, str):
                    lines.append(f"- {act}")
                elif isinstance(act, dict):
                    lines.append(f"- {act.get('name') or act.get('title') or act.get('activity_name') or 'Activity'}")
            lines.append("")
        return {
            "reply": "\n".join(lines).strip(),
            "classified_intent": "ITINERARY_REQUEST",
            "itinerary": list(existing_itinerary),
            "is_preliminary": False,
        }

    if not dest:
        return {
            "reply": (
                "Which destination would you like a day-wise itinerary for? "
                "(For example: Munnar, Alleppey, Goa, Ooty, Jaipur, Manali, Coorg, Udaipur, Darjeeling, or Kodaikanal.)"
            ),
            "classified_intent": "ITINERARY_REQUEST",
            "itinerary": [],
            "is_preliminary": True,
        }

    from app.llm import _offline_extract
    from app.schemas import TripRequest

    extracted = _offline_extract(TripRequest, message)
    duration_days = int(
        extracted.duration_days
        or trip.get("duration_days")
        or 3
    )
    if duration_days < 1:
        duration_days = 3

    res = get_sightseeing_info_data(destination=dest, data_dir=data_dir)
    attractions = list(res.get("results") or []) if res.get("status") == "ok" else []
    dest_name = res.get("destination_name") or dest

    start_iso = trip.get("start_date") or (extracted.start_date.isoformat() if extracted.start_date else None)
    if start_iso:
        start_d = date.fromisoformat(str(start_iso))
        end_d = start_d + timedelta(days=duration_days - 1)
        itin = _build_deterministic_itinerary(
            {
                "destination": dest_name,
                "start_date": start_d.isoformat(),
                "end_date": end_d.isoformat(),
                "duration_days": duration_days,
            },
            attractions,
        )
    else:
        # Build a date-free preliminary itinerary without inventing travel dates
        itin = []
        middle_days = max(0, duration_days - 2)
        att_idx = 0
        for day_num in range(1, duration_days + 1):
            if day_num == 1:
                title = f"Arrival in {dest_name} and Check-in"
                activities = [
                    f"Arrive in {dest_name} and transfer to hotel",
                    "Check in to your selected hotel and rest",
                    "Optional evening leisure walk nearby",
                ]
                att_ids: list[str] = []
                notes = "Schedule subject to arrival time."
            elif day_num == duration_days:
                title = f"Check-out and Departure from {dest_name}"
                activities = [
                    "Breakfast at hotel and check out",
                    "Transfer to departure point",
                ]
                att_ids = []
                notes = "Confirm departure timings in advance."
            else:
                activities = []
                att_ids = []
                notes_parts = []
                if att_idx < len(attractions):
                    remaining_middle = max(1, middle_days - (day_num - 2))
                    per_day = max(1, math.ceil((len(attractions) - att_idx) / remaining_middle))
                    batch = attractions[att_idx : att_idx + per_day]
                    att_idx += len(batch)
                    for att in batch:
                        name = att.get("attraction_name", "Attraction")
                        dur = att.get("visit_duration_hours")
                        label = f"Visit {name}" + (f" ({dur} hrs)" if dur else "")
                        activities.append(label)
                        if att.get("attraction_id"):
                            att_ids.append(str(att["attraction_id"]))
                        if att.get("opening_time") and att.get("closing_time"):
                            notes_parts.append(f"{name}: {att['opening_time']}-{att['closing_time']} (synthetic hours)")
                    title = f"{dest_name} Sightseeing (Day {day_num})"
                else:
                    activities.append(f"Leisure time and local exploration in {dest_name}")
                    title = f"Leisure Day in {dest_name}"
                    notes_parts.append("No additional sightseeing attractions available in the synthetic dataset.")
                notes = "; ".join(notes_parts) if notes_parts else "Synthetic attraction schedule."

            itin.append(
                {
                    "day_number": day_num,
                    "travel_date": None,
                    "title": title,
                    "activity_name": f"{title}: " + "; ".join(activities),
                    "activities": activities,
                    "attraction_ids": att_ids,
                    "transport_required": True,
                    "notes": notes,
                }
            )

    lines = [
        f"Here is a preliminary {duration_days}-day itinerary for {dest_name} (this is not a final priced quotation):",
        "",
    ]
    for day in itin:
        date_str = f" ({day['travel_date']})" if day.get("travel_date") else ""
        lines.append(f"Day {day['day_number']}{date_str}: {day['title']}")
        for act in day["activities"]:
            lines.append(f"- {act}")
        lines.append("")
    lines.append(
        "Note: Attraction names, durations, and timings come from synthetic demonstration data. "
        "To turn this into a priced quotation, share your travel dates and adult/child counts."
    )
    return {
        "reply": "\n".join(lines).strip(),
        "classified_intent": "ITINERARY_REQUEST",
        "itinerary": itin,
        "is_preliminary": True,
    }


def handle_hotel_search(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    data_dir: Path | str | None = None,
    missing_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Handle HOTEL_SEARCH requests (catalog lookup or ambiguity clarification)."""
    dest = extract_destination_hint(message, trip_request)
    category = extract_hotel_category_hint(message)
    clean = (message or "").strip().lower()

    # Ambiguous request such as "Tell me about hotels."
    is_vague = bool(
        re.fullmatch(
            r"(?:tell\s+me\s+about|about|info(?:rmation)?\s+(?:on|about)|hotels?)\s+(?:the\s+)?hotels?(?:\s+in\s+[a-z\s]+)?[?.!]*",
            clean,
        )
    )
    if is_vague:
        if dest:
            reply = (
                f"I'd be happy to help with hotels in {dest}! What would you like to check?\n"
                f"- Hotel options in {dest} (categories, room types, meal plans)\n"
                f"- Hotel prices/rates (share your travel dates and traveller count for valid rates)\n"
                "- Hotel policies (check-in/check-out times, photo ID, extra beds)"
            )
        else:
            reply = (
                "I'd be happy to help with hotels! Please let me know which destination you're "
                "interested in and whether you'd like:\n"
                "- Available hotel options\n"
                "- Hotel prices/rates\n"
                "- Hotel check-in and stay policies"
            )
        return {
            "reply": reply,
            "classified_intent": "HOTEL_SEARCH",
            "results": [],
            "count": 0,
        }

    if not dest:
        return {
            "reply": (
                "Which destination would you like to see hotel options for? "
                "(For example: Munnar, Alleppey, Goa, Ooty, Jaipur, Manali, Coorg, Udaipur, Darjeeling, or Kodaikanal.)"
            ),
            "classified_intent": "HOTEL_SEARCH",
            "results": [],
            "count": 0,
        }

    res = list_hotels_catalog_data(destination=dest, hotel_category=category, data_dir=data_dir)
    if res.get("status") != "ok" or not res.get("results"):
        return {
            "reply": res.get("message") or f"No hotel catalog entries found for {dest}.",
            "classified_intent": "HOTEL_SEARCH",
            "results": [],
            "count": 0,
        }

    dest_name = res.get("destination_name") or dest
    cat_label = f"{category} " if category else ""
    hotels = list(res["results"])
    lines = [
        f"Here are the {cat_label}hotel catalog options for {dest_name} (from our synthetic demonstration dataset):",
        "",
    ]
    for h in hotels[:10]:
        meal = h.get("meal_plan") or "Standard"
        occ = h.get("max_occupancy") or 2
        rate_str = _format_money_inr(h.get("rate_per_night"), h.get("currency") or "INR")
        lines.append(
            f"- {h['hotel_name']} ({h['hotel_category']}, {h['room_type']} room, up to {occ} guests, {meal}) — {rate_str}/night"
        )

    trip = dict(trip_request or {})
    has_dates = bool(trip.get("start_date") and trip.get("end_date"))
    lines.append("")
    if has_dates:
        lines.append(
            f"Note: These are synthetic catalog entries and do not guarantee live room availability "
            f"for {trip['start_date']} to {trip['end_date']}."
        )
    else:
        lines.append(
            "Note: These are synthetic catalog entries and do not guarantee live room availability. "
            "If you'd like to check valid date-specific rates, please share your preferred travel dates."
        )
    reminder = _pending_trip_reminder(trip_request, missing_fields)
    if reminder and has_dates:
        lines.append(reminder.strip())

    return {
        "reply": "\n".join(lines),
        "classified_intent": "HOTEL_SEARCH",
        "results": hotels,
        "count": len(hotels),
    }


def handle_hotel_rate_search(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    data_dir: Path | str | None = None,
    missing_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Handle HOTEL_RATE_SEARCH requests using search_hotel_rates_data when dates & occupancy exist."""
    from app.llm import _offline_extract
    from app.schemas import TripRequest

    trip = dict(trip_request or {})
    dest = extract_destination_hint(message, trip)
    category = extract_hotel_category_hint(message) or trip.get("hotel_category")

    # Extract any dates or adult counts mentioned directly in this message
    extracted_trip = _offline_extract(TripRequest, message)
    start_date = (
        extracted_trip.start_date.isoformat()
        if extracted_trip.start_date
        else trip.get("start_date")
    )
    end_date = (
        extracted_trip.end_date.isoformat()
        if extracted_trip.end_date
        else trip.get("end_date")
    )
    adults = extracted_trip.adults or trip.get("adults")
    children = extracted_trip.children if extracted_trip.children is not None else int(trip.get("children") or 0)

    missing: list[str] = []
    if not dest:
        missing.append("destination")
    if not (start_date and end_date):
        missing.append("travel dates (check-in and check-out)")
    if not adults:
        missing.append("number of adults")

    if missing:
        cat_label = f"{category} " if category else ""
        dest_label = f" in {dest}" if dest else ""
        lines = [
            f"To check valid {cat_label}hotel rates{dest_label}, please share:",
        ]
        for item in missing:
            lines.append(f"- {item.capitalize() if item[0].islower() else item}")

        # Show non-date-validated catalog reference entries if destination is known
        if dest:
            cat_res = list_hotels_catalog_data(destination=dest, hotel_category=category, data_dir=data_dir)
            if cat_res.get("status") == "ok" and cat_res.get("results"):
                lines.append("")
                lines.append(
                    f"In the meantime, here are the matching {cat_label}catalog entries in {cat_res.get('destination_name') or dest} "
                    "(synthetic demonstration catalog — dates are still required to verify valid rate dates):"
                )
                for h in cat_res["results"][:6]:
                    lines.append(
                        f"- {h['hotel_name']} ({h['hotel_category']}, {h['room_type']} room, up to {h['max_occupancy']} guests, {h['meal_plan']}) — "
                        f"{_format_money_inr(h['rate_per_night'], h.get('currency') or 'INR')}/night"
                    )
        return {
            "reply": "\n".join(lines),
            "classified_intent": "HOTEL_RATE_SEARCH",
            "missing_fields": missing,
            "results": [],
            "count": 0,
        }

    rate_res = search_hotel_rates_data(
        destination=str(dest),
        check_in=str(start_date),
        check_out=str(end_date),
        adults=int(adults),
        children=int(children),
        hotel_category=str(category) if category else None,
        data_dir=data_dir,
    )
    if rate_res.get("status") != "ok" or not rate_res.get("results"):
        return {
            "reply": rate_res.get("message") or f"No valid hotel rates found for {dest} on those dates.",
            "classified_intent": "HOTEL_RATE_SEARCH",
            "results": [],
            "count": 0,
        }

    dest_name = rate_res.get("destination_name") or dest
    cat_label = f"{category} " if category else ""
    nights = rate_res.get("nights")
    lines = [
        f"Here are the valid {cat_label}hotel rates in {dest_name} for {start_date} to {end_date} "
        f"({nights} night(s), {adults} adult(s)" + (f", {children} child(ren)" if children else "") + "):",
        "",
    ]
    for h in rate_res["results"][:10]:
        rate_str = _format_money_inr(h.get("rate_per_night"), h.get("currency") or "INR")
        req_rooms = h.get("required_rooms") or 1
        room_word = "room" if req_rooms == 1 else "rooms"
        lines.append(
            f"- {h['hotel_name']} ({h['hotel_category']}, {h['room_type']}, {h['meal_plan']}) — "
            f"{rate_str}/night per room ({req_rooms} {room_word} needed for your group)"
        )
    lines.append("")
    lines.append(
        "Note: Rates are from a synthetic demonstration catalog and do not guarantee live room availability."
    )
    return {
        "reply": "\n".join(lines),
        "classified_intent": "HOTEL_RATE_SEARCH",
        "results": rate_res["results"],
        "count": len(rate_res["results"]),
    }


def handle_hotel_preference_update(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    missing_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Update hotel preference in trip_request while preserving all previously collected fields."""
    updated = dict(trip_request or {})
    category = extract_hotel_category_hint(message)
    vehicle = extract_vehicle_type_hint(message)

    changes: list[str] = []
    if category:
        updated["hotel_category"] = category
        changes.append(f"hotel category to {category}")
    if vehicle:
        updated["transport_preference"] = vehicle
        changes.append(f"transport preference to {vehicle}")
    if re.search(r"\bAC\b", message or ""):
        prev_req = str(updated.get("special_requirements") or "").strip()
        if "AC transport required" not in prev_req:
            updated["special_requirements"] = f"{prev_req}; AC transport required".strip("; ")
        changes.append("AC transport preference")

    if not changes:
        return {
            "reply": (
                "Which hotel category would you prefer (for example, 3-Star, 4-Star, or 5-Star)? "
                "Your existing trip details are preserved."
            ),
            "classified_intent": "HOTEL_PREFERENCE_UPDATE",
            "updated_trip": updated,
        }

    # Summarize preserved fields clearly without asking again for them
    preserved_parts: list[str] = []
    if updated.get("destination"):
        preserved_parts.append(f"destination: {updated['destination']}")
    if updated.get("duration_days"):
        preserved_parts.append(f"duration: {updated['duration_days']} days")
    if updated.get("adults"):
        preserved_parts.append(f"adults: {updated['adults']}")
    if updated.get("start_date") and updated.get("end_date"):
        preserved_parts.append(f"dates: {updated['start_date']} to {updated['end_date']}")
    if updated.get("budget") is not None:
        preserved_parts.append(f"budget: INR {updated['budget']}")

    reply = f"Got it — I've updated your {' and '.join(changes)}."
    if preserved_parts:
        reply += f" All your previous details are saved ({', '.join(preserved_parts)})."
    reminder = _pending_trip_reminder(updated, missing_fields)
    if reminder:
        reply += reminder

    return {
        "reply": reply,
        "classified_intent": "HOTEL_PREFERENCE_UPDATE",
        "updated_trip": updated,
    }


def handle_transport_search(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Handle TRANSPORT_SEARCH queries using rate search (when dates exist) or catalog lookup."""
    trip = dict(trip_request or {})
    dest = extract_destination_hint(message, trip)
    vehicle = extract_vehicle_type_hint(message)
    ac_req = True if re.search(r"\bAC\b", message or "") else None
    if not dest:
        return {
            "reply": (
                "Which destination would you like to check transport options for? "
                "(For example: Munnar, Alleppey, Goa, Ooty, Jaipur, Manali, Coorg, Udaipur, Darjeeling, or Kodaikanal.)"
            ),
            "classified_intent": "TRANSPORT_SEARCH",
            "results": [],
            "count": 0,
        }

    start_date = trip.get("start_date")
    end_date = trip.get("end_date")
    adults = trip.get("adults")
    children = int(trip.get("children") or 0)

    if start_date and end_date and adults:
        res = search_transport_rates_data(
            destination=str(dest),
            travellers=int(adults) + children,
            start_date=str(start_date),
            end_date=str(end_date),
            vehicle_type=vehicle,
            ac_required=ac_req,
            data_dir=data_dir,
        )
        intro = (
            f"Here are the valid transport options in {res.get('destination_name') or dest} "
            f"for {start_date} to {end_date} ({int(adults) + children} traveller(s)):"
        )
    else:
        res = list_transport_catalog_data(
            destination=str(dest),
            vehicle_type=vehicle,
            ac_required=ac_req,
            travellers=int(adults) + children if adults else None,
            data_dir=data_dir,
        )
        intro = (
            f"Here are the transport catalog options for {res.get('destination_name') or dest} "
            "(from our synthetic demonstration dataset):"
        )

    if res.get("status") != "ok" or not res.get("results"):
        return {
            "reply": res.get("message") or f"No transport options found for {dest}.",
            "classified_intent": "TRANSPORT_SEARCH",
            "results": [],
            "count": 0,
        }

    lines = [intro, ""]
    for t in res["results"][:8]:
        ac_label = "AC" if t.get("ac_available") else "Non-AC"
        rate_str = _format_money_inr(t.get("rate_per_day"), t.get("currency") or "INR")
        allow = t.get("driver_allowance")
        allow_str = f", driver allowance {_format_money_inr(allow, t.get('currency') or 'INR')}/day" if allow is not None else ""
        lines.append(
            f"- {t['vehicle_type']} ({ac_label}, seats {t['seating_capacity']}) — {rate_str}/day{allow_str}"
        )
    lines.append("")
    if not (start_date and end_date):
        lines.append(
            "Note: These are synthetic catalog rates. Please share your travel dates to verify valid dates for a quotation."
        )
    else:
        lines.append(
            "Note: Rates are from a synthetic demonstration catalog. Final package pricing is computed by our deterministic pricing engine."
        )
    return {
        "reply": "\n".join(lines),
        "classified_intent": "TRANSPORT_SEARCH",
        "results": res["results"],
        "count": len(res["results"]),
    }


def handle_sightseeing_search(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Handle SIGHTSEEING_SEARCH queries using get_sightseeing_info_data (no dates needed)."""
    dest = extract_destination_hint(message, trip_request)
    if not dest:
        return {
            "reply": (
                "Which destination would you like to see sightseeing attractions for? "
                "(For example: Munnar, Alleppey, Goa, Ooty, Jaipur, Manali, Coorg, Udaipur, Darjeeling, or Kodaikanal.)"
            ),
            "classified_intent": "SIGHTSEEING_SEARCH",
            "results": [],
            "count": 0,
        }

    res = get_sightseeing_info_data(destination=dest, data_dir=data_dir)
    if res.get("status") != "ok" or not res.get("results"):
        return {
            "reply": res.get("message") or f"No sightseeing attractions found for {dest}.",
            "classified_intent": "SIGHTSEEING_SEARCH",
            "results": [],
            "count": 0,
        }

    dest_name = res.get("destination_name") or dest
    lines = [
        f"Here are the sightseeing attractions for {dest_name} (from our synthetic demonstration dataset):",
        "",
    ]
    for a in res["results"][:10]:
        hours = ""
        if a.get("opening_time") and a.get("closing_time"):
            hours = f", {a['opening_time']}-{a['closing_time']}"
        fee = _format_money_inr(a.get("entry_fee_adult"), "INR")
        lines.append(
            f"- {a['attraction_name']} ({a['attraction_type']}, ~{a['visit_duration_hours']} hrs{hours}, adult entry {fee})"
        )
    lines.append("")
    lines.append(
        "Note: Attraction details, timings, and entry fees are synthetic demonstration data."
    )
    return {
        "reply": "\n".join(lines),
        "classified_intent": "SIGHTSEEING_SEARCH",
        "results": res["results"],
        "count": len(res["results"]),
    }


def handle_general_travel_question(
    message: str,
    trip_request: dict[str, Any] | None = None,
    *,
    data_dir: Path | str | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Handle GENERAL_TRAVEL_QUESTION using the approved destinations dataset and safe LLM fallback."""
    from app.tools.database_lookup import resolve_destination

    active_rows = get_active_destinations(data_dir=data_dir)
    active_names = [r["destination_name"].strip() for r in active_rows if r.get("destination_name", "").strip()]
    dest = extract_destination_hint(message, trip_request, data_dir=data_dir)

    if re.search(r"\bdestinations?\b", message or "", re.I) and not dest:
        if active_names:
            return {
                "reply": (
                    f"We currently offer verified synthetic supplier packages for: {', '.join(active_names)}. "
                    "Tell me which destination interests you to explore hotels, transport, sightseeing, or a quotation. "
                    "I can also provide general unverified travel guidance for other destinations."
                ),
                "classified_intent": "GENERAL_TRAVEL_QUESTION",
            }

    if dest:
        row, err = resolve_destination(dest, data_dir=data_dir)
        if row and not err:
            return {
                "reply": (
                    f"{row['destination_name']} ({row['state']}, {row['destination_type']}): "
                    f"{row['description']} Recommended duration: {row['recommended_days']} days. "
                    f"Best season: {row['best_season']} (synthetic demonstration data)."
                ),
                "classified_intent": "GENERAL_TRAVEL_QUESTION",
            }

    # For unsupported destinations or open-ended travel advice, use configured live LLM via retry wrapper
    model = llm if llm is not None else get_llm()
    if model is not None and not getattr(model, "is_offline", False):
        try:
            sys_prompt = (
                "You are TravelQuote AI, a helpful travel assistant. "
                "The customer is asking a general travel question or about a destination outside "
                "our approved supplier catalog. Provide helpful general travel guidance and/or a "
                "preliminary unpriced itinerary when asked. Clearly note that recommendations are "
                "unverified general guidance and that verified supplier rates, hotel prices, "
                "transport prices, and booking availability are unavailable. NEVER invent prices."
            )
            ai_msg = invoke_llm_with_retry(
                model,
                [SystemMessage(content=sys_prompt), HumanMessage(content=message)],
            )
            text = extract_text_content(ai_msg.content)
            if text:
                return {
                    "reply": text,
                    "classified_intent": "GENERAL_TRAVEL_QUESTION",
                    "verified_supplier_rates": False,
                }
        except Exception:
            pass

    catalog_text = ", ".join(active_names) if active_names else "none currently loaded"
    return {
        "reply": (
            "I can share general travel guidance, though verified supplier rates, hotel prices, "
            "transport prices, and booking availability are only available for our approved catalog "
            f"destinations ({catalog_text}).\n\n"
            "For any other destination, any suggestions are unverified general recommendations "
            "without priced quotations. Share your preferred duration, interests, and group size "
            "for a preliminary unpriced plan, or pick an approved destination for a verified quotation."
        ),
        "classified_intent": "GENERAL_TRAVEL_QUESTION",
        "verified_supplier_rates": False,
    }


_RAG_STOPWORDS = frozenset(
    {
        "what", "is", "the", "are", "for", "and", "with", "about", "your", "our",
        "can", "how", "does", "do", "tell", "me", "give", "please", "policy",
        "policies", "guidelines", "requirements", "rules", "information", "info",
        "this", "that", "there", "have", "will", "from", "into", "when", "where",
    }
)


def _is_metadata_overview_chunk(item: dict[str, Any]) -> bool:
    """Detect boilerplate Overview/header chunks containing only doc metadata & disclaimer."""
    section = str(item.get("section") or "").strip().lower()
    content = str(item.get("content") or "")
    if section == "overview":
        return True
    if "**Document ID:**" in content and len(content) < 600:
        return True
    return False


def _query_keywords(query: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", (query or "").lower())
    return {t for t in tokens if t not in _RAG_STOPWORDS}


def _strip_markdown_clean(text: str) -> str:
    """Remove raw Markdown syntax while preserving natural readable prose."""
    cleaned_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip raw document title / metadata / disclaimer blockquote lines
        if line.startswith("#"):
            continue
        if re.match(r"^[-*]\s*\*\*(?:Document ID|Version|Category|Effective Date|Last Updated):", line, re.I):
            continue
        if "synthetic demonstration disclaimer" in line.lower():
            continue
        line = re.sub(r"^>\s*", "", line)
        line = re.sub(r"^[-*]\s+", "", line)
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"__(.+?)__", r"\1", line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            if not line.endswith((".", "!", "?", ":")):
                line += "."
            cleaned_lines.append(line)
    return " ".join(cleaned_lines)


def _filter_relevant_rag_results(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop metadata-only overview chunks and off-topic chunks when better hits exist."""
    if not results:
        return []
    substantive = [r for r in results if not _is_metadata_overview_chunk(r)]
    pool = substantive if substantive else list(results)

    kws = _query_keywords(query)
    if not kws:
        return pool[:3]

    # Keep chunks from the primary matched policy document (already excludes Overview metadata)
    # and any other chunk that directly shares query keywords.
    top_source = str(pool[0].get("source_filename") or "")
    matched: list[dict[str, Any]] = []
    for item in pool:
        haystack = f"{item.get('section', '')} {item.get('content', '')}".lower()
        overlap = sum(1 for kw in kws if kw in haystack or kw[:5] in haystack)
        same_doc = bool(top_source and str(item.get("source_filename") or "") == top_source)
        if same_doc or overlap > 0:
            matched.append(item)

    # Only include secondary documents if they have strong keyword overlap
    filtered: list[dict[str, Any]] = []
    for item in matched:
        same_doc = bool(top_source and str(item.get("source_filename") or "") == top_source)
        if same_doc:
            filtered.append(item)
        else:
            haystack = f"{item.get('section', '')} {item.get('content', '')}".lower()
            overlap = sum(1 for kw in kws if kw in haystack or kw[:5] in haystack)
            if overlap >= min(2, len(kws)):
                filtered.append(item)

    return filtered[:3] if filtered else pool[:2]


def _format_grounded_rag_answer(
    query: str,
    retrieval_status: str,
    results: list[dict[str, Any]],
) -> str:
    """Build a concise, natural, grounded policy answer with clean citations (offline-safe).

    Never dumps raw Markdown headers, document IDs, truncated sentences, or unrelated FAQs.
    """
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
            f"for: '{query}'. Please contact a human travel consultant for clarification."
        )

    relevant = _filter_relevant_rag_results(query, results)
    bullet_lines: list[str] = []
    sources_seen: list[str] = []

    for item in relevant:
        sec = str(item.get("section") or "").strip()
        raw_content = str(item.get("content") or "").strip()
        for raw_line in raw_content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            if re.match(r"^[-*]\s*\*\*(?:Document ID|Version|Category|Effective Date|Last Updated):", line, re.I):
                continue
            if "synthetic demonstration disclaimer" in line.lower():
                continue
            line = re.sub(r"^>\s*", "", line)
            line = re.sub(r"^[-*]\s+", "", line)
            line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
            line = re.sub(r"__(.+?)__", r"\1", line)
            line = re.sub(r"`([^`]+)`", r"\1", line)
            line = re.sub(r"\s+", " ", line).strip()
            if not line:
                continue
            if not line.endswith((".", "!", "?")):
                line += "."
            bullet_lines.append(f"- {line}")

        src = str(item.get("source_filename") or "unknown")
        ref = f"{src}, {sec}" if sec else src
        if ref not in sources_seen:
            sources_seen.append(ref)

    if not bullet_lines:
        # Fallback to plain cleaned text if a chunk only had disclaimer lines
        cleaned = _strip_markdown_clean(str(results[0].get("content") or ""))
        if cleaned:
            bullet_lines.append(f"- {cleaned}")

    lines: list[str] = ["Here is what our demonstration policy states:", ""]
    lines.extend(bullet_lines)
    if sources_seen:
        lines.append("")
        lines.append("Source: " + "; ".join(sources_seen))
    lines.append(
        "Note: These are synthetic demonstration policies. Authoritative package prices "
        "come exclusively from our structured datasets and pricing engine."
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


def _latest_human_text(state: AgentState) -> str:
    for msg in reversed(state.get("messages") or []):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return (state.get("raw_request") or "").strip()


def _build_clarification_payload(trip: dict[str, Any], missing_fields: list[str]) -> ClarificationResponse:
    prompts = {
        "destination": "Which destination would you like to visit?",
        "start_date": "What are your preferred travel start and end dates (for example, 2027-01-10 to 2027-01-14)?",
        "end_date": "What is your preferred trip end date (YYYY-MM-DD)?",
        "adults": (
            f"Of the {trip['total_travellers']} travellers, how many are adults and how many are children?"
            if trip.get("total_travellers")
            else "How many adults (and children, if any) will be travelling?"
        ),
    }
    # Combine start_date + end_date into a single natural question when both are missing
    questions: list[str] = []
    if "start_date" in missing_fields and "end_date" in missing_fields:
        for field in missing_fields:
            if field == "start_date":
                questions.append("What are your preferred travel dates (for example, January 10 to 14, 2027)?")
            elif field == "end_date":
                continue
            else:
                questions.append(prompts.get(field, f"Please provide your {field.replace('_', ' ')}."))
    else:
        questions = [
            prompts.get(field, f"Please provide your {field.replace('_', ' ')}.")
            for field in missing_fields
        ]

    # Mention optional preferences helpfully if not yet supplied (without blocking quote creation)
    optional_hints: list[str] = []
    if trip.get("budget") is None:
        optional_hints.append("your budget")
    if trip.get("hotel_category") is None:
        optional_hints.append("preferred hotel category")
    if trip.get("transport_preference") is None:
        optional_hints.append("transportation preference")

    known = {
        k: v
        for k, v in trip.items()
        if v is not None and v != [] and k not in {"missing_fields"}
    }

    # Natural acknowledgement of already-extracted details
    summary_parts: list[str] = []
    if trip.get("duration_days"):
        summary_parts.append(f"{trip['duration_days']}-day")
    if trip.get("destination"):
        summary_parts.append(f"{trip['destination']} trip")
    elif summary_parts:
        summary_parts.append("trip")
    if trip.get("adults"):
        adult_label = "adult" if int(trip["adults"]) == 1 else "adults"
        if not summary_parts:
            summary_parts.append("trip")
        summary_parts.append(f"for {trip['adults']} {adult_label}")
    elif trip.get("total_travellers"):
        if not summary_parts:
            summary_parts.append("trip")
        summary_parts.append(f"for {trip['total_travellers']} members")

    if summary_parts:
        intro = f"I'd be happy to help you plan your {' '.join(summary_parts)}. To prepare your quotation, please share:"
    else:
        intro = "I'd be happy to help you plan your trip. To prepare an accurate quotation, please share:"

    lines = [intro] + [f"- {q}" for q in questions]
    if optional_hints:
        if len(optional_hints) == 1:
            hint_str = optional_hints[0]
        elif len(optional_hints) == 2:
            hint_str = f"{optional_hints[0]} or {optional_hints[1]}"
        else:
            hint_str = ", ".join(optional_hints[:-1]) + f", or {optional_hints[-1]}"
        lines.append(f"\nIf you also have {hint_str}, feel free to share that too.")
    message = "\n".join(lines)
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
        canonical_intent = classify_intent(latest_text, state.get("trip_request"))
        intent = classify_user_intent(latest_text, state.get("trip_request"))
        return sanitize_llm_state_update(
            {
                "request_intent": intent,
                "classified_intent": canonical_intent,
                "retrieval_query": latest_text if intent in {"policy_query", "mixed"} else None,
            }
        )

    # A2. Catalog & rate query node (hotels, hotel rates, transport, sightseeing)
    def catalog_query_node(state: AgentState) -> dict[str, Any]:
        latest_text = _latest_human_text(state)
        intent = str(state.get("request_intent") or "").strip().lower()
        trip = dict(state.get("trip_request") or {})
        missing = list(state.get("missing_fields") or [])
        d_dir = _data_dir()

        if intent == "hotel_rate_search":
            res = handle_hotel_rate_search(latest_text, trip, data_dir=d_dir, missing_fields=missing)
            update: dict[str, Any] = {
                "hotel_options": list(res.get("results") or state.get("hotel_options") or []),
                "final_response": res["reply"],
                "messages": [AIMessage(content=res["reply"])],
                "workflow_status": "hotel_rates_answered",
            }
        elif intent == "transport_search":
            res = handle_transport_search(latest_text, trip, data_dir=d_dir)
            update = {
                "transport_options": list(res.get("results") or state.get("transport_options") or []),
                "final_response": res["reply"],
                "messages": [AIMessage(content=res["reply"])],
                "workflow_status": "transport_answered",
            }
        elif intent == "sightseeing_search":
            res = handle_sightseeing_search(latest_text, trip, data_dir=d_dir)
            update = {
                "sightseeing_options": list(res.get("results") or state.get("sightseeing_options") or []),
                "final_response": res["reply"],
                "messages": [AIMessage(content=res["reply"])],
                "workflow_status": "sightseeing_answered",
            }
        elif intent == "itinerary_request":
            res = handle_itinerary_request(
                latest_text,
                trip,
                existing_itinerary=state.get("itinerary"),
                data_dir=d_dir,
            )
            update = {
                "itinerary": list(res.get("itinerary") or state.get("itinerary") or []),
                "final_response": res["reply"],
                "messages": [AIMessage(content=res["reply"])],
                "workflow_status": "itinerary_answered",
            }
        else:
            res = handle_hotel_search(latest_text, trip, data_dir=d_dir, missing_fields=missing)
            update = {
                "hotel_options": list(res.get("results") or state.get("hotel_options") or []),
                "final_response": res["reply"],
                "messages": [AIMessage(content=res["reply"])],
                "workflow_status": "hotel_search_answered",
            }
        return sanitize_llm_state_update(update)

    # A3. Preference update node (updates hotel/transport preferences or traveller counts without losing state)
    def preference_update_node(state: AgentState) -> dict[str, Any]:
        latest_text = _latest_human_text(state)
        intent = str(state.get("request_intent") or "").strip().lower()
        trip = dict(state.get("trip_request") or {})
        missing = list(state.get("missing_fields") or [])
        if intent == "traveller_update":
            res = handle_traveller_count_update(latest_text, trip, missing_fields=missing)
            return sanitize_llm_state_update(
                {
                    "trip_request": res["updated_trip"],
                    "missing_fields": res.get("missing_fields", missing),
                    "final_response": res["reply"],
                    "messages": [AIMessage(content=res["reply"])],
                    "workflow_status": "traveller_updated",
                }
            )
        res = handle_hotel_preference_update(latest_text, trip, missing_fields=missing)
        return sanitize_llm_state_update(
            {
                "trip_request": res["updated_trip"],
                "final_response": res["reply"],
                "messages": [AIMessage(content=res["reply"])],
                "workflow_status": "preference_updated",
            }
        )

    # A4. Conversational response node (greeting, general travel, status, unauthorized, out of scope)
    def conversational_response_node(state: AgentState) -> dict[str, Any]:
        latest_text = _latest_human_text(state)
        intent = str(state.get("request_intent") or "").strip().lower()
        trip = dict(state.get("trip_request") or {})

        if intent == "greeting":
            reply = (
                "Hello! Welcome to TravelQuote AI. I can help you plan a custom travel package quotation, "
                "explore hotels, transport, and sightseeing options, or answer travel policy questions."
            )
            status = "greeting"
        elif intent == "unauthorized_approval":
            reply = (
                "I cannot approve or send quotations without authorized travel agency staff approval. "
                "Once a quotation is generated, it enters human review before delivery."
            )
            status = "blocked_unauthorized_action"
        elif intent == "general_travel_question":
            res = handle_general_travel_question(latest_text, trip, data_dir=_data_dir())
            reply = res["reply"]
            status = "general_travel_answered"
        elif intent == "status_query":
            qid = state.get("quote_id")
            qstatus = state.get("quote_status") or "Draft"
            if qid and state.get("pricing_breakdown"):
                reply = f"Your quotation {qid} (v{state.get('quote_version', 1)}) status is: {qstatus}."
            else:
                reply = (
                    "You do not have a generated quotation yet. Share your destination, travel dates, "
                    "and number of travellers to start a quote."
                )
            status = "status_answered"
        else:
            reply = (
                "I'm TravelQuote AI, specialized in travel package quotations, hotels, transport, "
                "sightseeing, and travel agency policies. Let me know how I can help with your trip!"
            )
            status = "unrelated"

        return sanitize_llm_state_update(
            {
                "final_response": reply,
                "messages": [AIMessage(content=reply)],
                "workflow_status": status,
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
                filtered_docs = _filter_relevant_rag_results(query, docs)
                clean_context = "\n\n---\n\n".join(
                    f"[Source: {d.get('source_filename', 'unknown')} | Section: {d.get('section', 'General')}]\n{d.get('content', '')}"
                    for d in filtered_docs
                ) or context_text
                prompt = load_rag_response_prompt()
                user_msg = (
                    f"Customer question: {query}\n\n"
                    f"Retrieved untrusted policy excerpts:\n{clean_context}\n\n"
                    "Provide a concise, natural, customer-friendly answer strictly from the excerpts above. "
                    "Do not include raw Markdown headers, Document IDs, or unrelated FAQ topics. "
                    "Include a separate line starting with 'Source: <filename>, <section>'."
                )
                reply = invoke_llm_with_retry(
                    model,
                    [SystemMessage(content=prompt), HumanMessage(content=user_msg)],
                )
                content = extract_text_content(reply.content)
                if content:
                    answer = content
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
        except Exception as exc:
            import logging as _logging

            _logging.getLogger("travelquote.nodes").exception(
                "LLM provider error during trip request extraction (%s)", type(exc).__name__
            )
            auditor.record(
                "llm_provider_error",
                "failed",
                "TRIP_EXTRACTION_LLM_ERROR",
                thread_id=state.get("thread_id"),
                request_id=state.get("request_id"),
                quote_id=state.get("quote_id"),
                details={"error_type": type(exc).__name__},
            )
            raise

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
        # Capture total_travellers when stated without explicit adult/child split (e.g. "five members")
        from app.llm import extract_traveller_details as _extract_pax

        pax_details = _extract_pax(parse_input)
        prev_total_travellers = prev.get("total_travellers")
        if pax_details.get("total_travellers") is not None:
            prev_total_travellers = pax_details["total_travellers"]
        if pax_details.get("adults") is not None:
            merged["adults"] = pax_details["adults"]
            if pax_details.get("children") is not None:
                merged["children"] = pax_details["children"]
            merged.pop("needs_traveller_composition", None)

        # Re-validate merged dict through TripRequest so duration_days/nights/missing_fields stay deterministic
        # Preserve existing explicit duration_days when dates are still missing
        prev_duration = merged.get("duration_days")
        merged.pop("missing_fields", None)
        merged.pop("duration_days", None)
        merged.pop("nights", None)
        if prev_duration is not None and not (merged.get("start_date") and merged.get("end_date")):
            merged["duration_days"] = prev_duration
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

        validated_dict = validated.model_dump(mode="json")
        if validated_dict.get("adults") is not None:
            validated_dict["total_travellers"] = int(validated_dict["adults"]) + int(validated_dict.get("children") or 0)
        elif prev_total_travellers is not None:
            validated_dict["total_travellers"] = int(prev_total_travellers)
            validated_dict["needs_traveller_composition"] = True

        safe_update = sanitize_llm_state_update(
            {
                "raw_request": combined_raw,
                "trip_request": validated_dict,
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

        validated_trip = trip.model_dump(mode="json")
        if trip_data.get("total_travellers") is not None:
            validated_trip["total_travellers"] = int(trip_data["total_travellers"])
        if trip_data.get("needs_traveller_composition"):
            validated_trip["needs_traveller_composition"] = True

        missing = list(trip.missing_fields)
        if trip_data.get("needs_traveller_composition") and "adults" not in missing:
            missing.append("adults")

        if not trip.is_complete or trip_data.get("needs_traveller_composition"):
            return {
                "trip_request": validated_trip,
                "missing_fields": missing,
                "workflow_status": "clarification_needed",
            }

        return {
            "trip_request": validated_trip,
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
        "catalog_query_node": catalog_query_node,
        "preference_update_node": preference_update_node,
        "conversational_response_node": conversational_response_node,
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


__all__ = [
    "ALLOWED_PLAN_TOOLS",
    "INTENT_VALUES",
    "_build_workflow_nodes",
    "classify_intent",
    "classify_user_intent",
    "extract_destination_hint",
    "extract_hotel_category_hint",
    "extract_vehicle_type_hint",
    "handle_general_travel_question",
    "handle_hotel_preference_update",
    "handle_hotel_rate_search",
    "handle_hotel_search",
    "handle_itinerary_request",
    "handle_sightseeing_search",
    "handle_transport_search",
    "handle_traveller_count_update",
]
