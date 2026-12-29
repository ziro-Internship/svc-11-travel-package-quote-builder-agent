"""Picks the language model (Day 8).

With LLM_MODEL set (see .env.example) the configured provider model (e.g. Gemini)
is used via `init_chat_model`. Without it, `OfflineLLM` runs: a deterministic
rule-based stand-in so the graph, tests, and evals work with no API key.

Never hardcode, log, or expose API credentials.
"""
from __future__ import annotations

import os
import re
import uuid
from datetime import datetime
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class _OfflineStructuredRunnable:
    """Minimal runnable returned by `OfflineLLM.with_structured_output`."""

    def __init__(self, schema: type[SchemaT]) -> None:
        self._schema = schema

    def invoke(self, messages: list[BaseMessage] | str) -> SchemaT:
        if isinstance(messages, str):
            text = messages
        else:
            human_msgs = [m for m in messages if isinstance(m, HumanMessage)]
            raw = human_msgs[-1].content if human_msgs else ""
            text = raw if isinstance(raw, str) else str(raw)
        return _offline_extract(self._schema, text)


_MONTH_NAMES = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
    "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)


def _parse_natural_date(month: str, day: str, year: str) -> str | None:
    for fmt in ("%B %d %Y", "%b %d %Y"):
        try:
            norm_month = "Sep" if month.lower() == "sept" else month
            return datetime.strptime(f"{norm_month} {int(day)} {year}", fmt).date().isoformat()
        except ValueError:
            continue
    return None


_IGNORED_DEST_WORDS = frozenset(
    {
        "india",
        "days",
        "day",
        "adults",
        "adult",
        "from",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)


_WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _to_int_token(token: str) -> int | None:
    low = token.strip().lower()
    if low.isdigit():
        return int(low)
    return _WORD_NUMBERS.get(low)


def _offline_extract(schema: type[SchemaT], text: str) -> SchemaT:
    """Rule-based offline extraction strictly for deterministic tests/demos."""
    from app.schemas import TripRequest

    if schema is TripRequest:
        data: dict[str, Any] = {}
        dest_match = re.search(
            r"\b(?:to|in|for|trip to|visit)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)",
            text,
        )
        if dest_match:
            candidate = dest_match.group(1).strip()
            if candidate.lower() not in _IGNORED_DEST_WORDS:
                data["destination"] = candidate
        if "destination" not in data:
            trip_match = re.search(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+trip\b", text)
            if trip_match:
                candidate = trip_match.group(1).strip()
                if candidate.lower() not in (_IGNORED_DEST_WORDS | {"plan", "night", "nights"}):
                    data["destination"] = candidate

        dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", text)
        if len(dates) >= 2:
            data["start_date"] = dates[0]
            data["end_date"] = dates[1]
        elif len(dates) == 1:
            data["start_date"] = dates[0]
        else:
            # Handle phrases like "January 10 to January 14, 2027"
            nat_range = re.search(
                rf"\b({_MONTH_NAMES})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\s+(?:to|-|through|until)\s+({_MONTH_NAMES})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})\b",
                text,
                re.I,
            )
            if nat_range:
                m1, d1, y1, m2, d2, y2 = nat_range.groups()
                start_iso = _parse_natural_date(m1, d1, y1 or y2)
                end_iso = _parse_natural_date(m2, d2, y2)
                if start_iso and end_iso:
                    data["start_date"] = start_iso
                    data["end_date"] = end_iso
            else:
                # Handle "10 Jan 2027 to 14 Jan 2027"
                dmy_range = re.search(
                    rf"\b(\d{{1,2}})\s+({_MONTH_NAMES})(?:\s+(\d{{4}}))?\s+(?:to|-|through|until)\s+(\d{{1,2}})\s+({_MONTH_NAMES})\s+(\d{{4}})\b",
                    text,
                    re.I,
                )
                if dmy_range:
                    d1, m1, y1, d2, m2, y2 = dmy_range.groups()
                    start_iso = _parse_natural_date(m1, d1, y1 or y2)
                    end_iso = _parse_natural_date(m2, d2, y2)
                    if start_iso and end_iso:
                        data["start_date"] = start_iso
                        data["end_date"] = end_iso

        adults_match = re.search(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+adults?\b",
            text,
            re.I,
        )
        if adults_match:
            parsed_adults = _to_int_token(adults_match.group(1))
            if parsed_adults:
                data["adults"] = parsed_adults

        children_match = re.search(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+child(?:ren)?\b",
            text,
            re.I,
        )
        if children_match:
            parsed_children = _to_int_token(children_match.group(1))
            if parsed_children is not None:
                data["children"] = parsed_children

        budget_match = re.search(
            r"(?:budget(?:\s+of|\s+is)?\s*|within\s*)(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            text,
            re.I,
        )
        if budget_match:
            data["budget"] = budget_match.group(1).replace(",", "")

        cat_match = re.search(r"\b([1-5]|one|two|three|four|five)[- ]?star\b", text, re.I)
        if cat_match:
            parsed_star = _to_int_token(cat_match.group(1))
            if parsed_star:
                data["hotel_category"] = f"{parsed_star}-Star"

        for vehicle in ("Tempo Traveller", "SUV", "Sedan", "Hatchback"):
            if re.search(rf"\b{re.escape(vehicle)}\b", text, re.I):
                data["transport_preference"] = vehicle
                break

        reqs: list[str] = []
        if re.search(r"\bAC\b", text):
            reqs.append("AC transport required")
        if re.search(r"\bbreakfast\b", text, re.I):
            reqs.append("Breakfast preferred")
        if reqs:
            data["special_requirements"] = "; ".join(reqs)

        return schema.model_validate(data)

    raise NotImplementedError(
        f"OfflineLLM.with_structured_output does not implement schema '{schema.__name__}'."
    )


class OfflineLLM:
    """Rule-based stand-in for an LLM. Good enough to test wiring, not to ship."""

    is_offline: bool = True

    def bind_tools(self, _tools: Any) -> OfflineLLM:
        return self

    def with_structured_output(self, schema: type[SchemaT]) -> _OfflineStructuredRunnable:
        return _OfflineStructuredRunnable(schema)

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"Here is what I found: {last.content}")
        text = last.content if isinstance(last, HumanMessage) else ""
        text = text if isinstance(text, str) else str(text)
        found = re.search(r"(?:find|look ?up|search)\s+(.+)", text, re.I)
        if found:
            return _call("lookup_record", {"query": found.group(1).strip(" .?!")})
        sent = re.search(r"(?:send|message)\s+(\w+)\s*[:,-]\s*(.+)", text, re.I)
        if sent:
            return _call("send_message", {"to": sent.group(1), "text": sent.group(2).strip()})
        return AIMessage(
            content=(
                "I can look up records ('find <name or city>') or send a message "
                "('send <name>: <text>')."
            )
        )


def _call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}],
    )


def get_llm_mode() -> str:
    """Return 'live' when LLM_MODEL is configured, otherwise 'offline'."""
    return "live" if os.getenv("LLM_MODEL", "").strip() else "offline"


def get_llm():
    """Instantiate the configured chat model or fall back to OfflineLLM."""
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        return OfflineLLM()
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, temperature=0)
