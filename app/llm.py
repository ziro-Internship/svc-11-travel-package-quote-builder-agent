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


def extract_text_content(content: Any) -> str:
    """Extract clean plain text from string, Pydantic, dict, or provider content-block lists."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, BaseModel):
        for attr in ("message", "summary", "reply", "text", "content"):
            val = getattr(content, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""
    if isinstance(content, dict):
        for key in ("text", "message", "summary", "reply", "content"):
            val = content.get(key)
            if val is not None and val is not content:
                extracted = extract_text_content(val)
                if extracted:
                    return extracted
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block.strip():
                    parts.append(block.strip())
            elif isinstance(block, dict):
                if block.get("type") in (None, "text") and isinstance(block.get("text"), str):
                    txt = block["text"].strip()
                    if txt:
                        parts.append(txt)
                else:
                    extracted = extract_text_content(block)
                    if extracted:
                        parts.append(extracted)
            elif isinstance(block, BaseModel):
                extracted = extract_text_content(block)
                if extracted:
                    parts.append(extracted)
        return "\n".join(parts).strip()
    return str(content).strip()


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
        "children",
        "child",
        "members",
        "member",
        "people",
        "persons",
        "person",
        "guests",
        "guest",
        "travellers",
        "traveller",
        "travelers",
        "traveler",
        "family",
        "group",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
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
    "eleven": 11,
    "twelve": 12,
}
_NUM_TOKEN = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"


def _to_int_token(token: str) -> int | None:
    low = token.strip().lower()
    if low.isdigit():
        return int(low)
    return _WORD_NUMBERS.get(low)


def extract_traveller_details(text: str) -> dict[str, int | None]:
    """Extract explicit adults, children, and/or total_travellers from natural language.

    Splits multi-clause sentences so an earlier clause like "change the hotel to 3-star"
    does not mask a later traveller update like "and increase travellers to six".
    Does NOT interpret star ratings, rooms, budgets, vehicle seating capacity, or
    days/nights as traveller counts, and does NOT assume total members are all adults.
    """
    clean = (text or "").strip()
    out: dict[str, int | None] = {
        "adults": None,
        "children": None,
        "total_travellers": None,
    }
    if not clean:
        return out

    # Explicit "all five are adults" / "all 5 of us are adults" / "5 are adults"
    all_adults = re.search(
        rf"\b(?:all\s+)?({_NUM_TOKEN})\s+(?:of\s+us\s+)?(?:are|is)\s+adults?\b",
        clean,
        re.I,
    )
    if all_adults:
        val = _to_int_token(all_adults.group(1))
        if val and val >= 1:
            out["adults"] = val
            out["children"] = 0
            out["total_travellers"] = val
            return out

    # Explicit adults count: "4 adults", "change it to three adults"
    adults_match = re.search(rf"(?<!-)\b({_NUM_TOKEN})\s+adults?\b", clean, re.I)
    if adults_match:
        val = _to_int_token(adults_match.group(1))
        if val and val >= 1:
            out["adults"] = val

    # Explicit children count: "1 child", "two children", "no children"
    no_children = re.search(r"\b(?:no|zero|0)\s+(?:child|children|kids?)\b", clean, re.I)
    if no_children:
        out["children"] = 0
    else:
        children_match = re.search(rf"(?<!-)\b({_NUM_TOKEN})\s+(?:child(?:ren)?|kids?)\b", clean, re.I)
        if children_match:
            val = _to_int_token(children_match.group(1))
            if val is not None and val >= 0:
                out["children"] = val

    if out["adults"] is not None:
        out["total_travellers"] = out["adults"] + (out["children"] or 0)
        return out

    # Unspecified adult/child composition: inspect each clause independently so
    # hotel/budget/room/duration updates in one clause never interfere with another.
    _NON_TRAVELLER_UNIT = (
        r"(?:[- ]?star|[- ]?seater|seats?|days?|nights?|inr|rs|km|hrs?|hours?|"
        r"rooms?|k|lakhs?|crores?|cabs?|vehicles?|hotels?|budget)\b"
    )
    clauses = re.split(r"\b(?:and|but|also|then)\b|[;,\n]+", clean, flags=re.I)
    for clause in clauses:
        seg = clause.strip()
        if not seg:
            continue

        # "family of five", "group of 4"
        m_group = re.search(rf"\b(?:family|group|party|team)\s+of\s+({_NUM_TOKEN})\b", seg, re.I)
        if m_group:
            val = _to_int_token(m_group.group(1))
            if val and 1 <= val <= 100:
                out["total_travellers"] = val
                return out

        # "5 members", "six people", "seven guests"
        m_unit = re.search(
            rf"(?<!-)\b({_NUM_TOKEN})\s+(?:members?|people|persons?|guests?|travellers?|travelers?|pax)\b",
            seg,
            re.I,
        )
        if m_unit:
            val = _to_int_token(m_unit.group(1))
            if val and 1 <= val <= 100:
                out["total_travellers"] = val
                return out

        # "increase the traveller count to seven", "increase travellers to six"
        m_explicit_upd = re.search(
            rf"\b(?:increase|decrease|reduce|change|update|make|set)\b.{{0,30}}"
            rf"\b(?:travellers?|travelers?|members?|people|persons?|guests?|pax|head\s*count|group\s*size)\b"
            rf"[^.\n]{{0,15}}\b(?:to|is|as)\s+({_NUM_TOKEN})(?!\s*{_NON_TRAVELLER_UNIT})\b",
            seg,
            re.I,
        )
        if m_explicit_upd:
            val = _to_int_token(m_explicit_upd.group(1))
            if val and 1 <= val <= 100:
                out["total_travellers"] = val
                return out

        # "make it six" / "change it to 5" — only when clause does NOT refer to hotel/room/budget/duration/cab
        if not re.search(r"\b(?:hotel|room|rooms|budget|price|cost|star|duration|days?|nights?|seater|cab|vehicle|car|suv|sedan)\b", seg, re.I):
            m_generic = re.search(
                rf"\b(?:make|change|update|set)\s+(?:it|us)\s+(?:to\s+)?({_NUM_TOKEN})(?!\s*{_NON_TRAVELLER_UNIT})\b",
                seg,
                re.I,
            )
            if m_generic:
                val = _to_int_token(m_generic.group(1))
                if val and 1 <= val <= 100:
                    out["total_travellers"] = val
                    return out

    return out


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
            words = [w.lower() for w in candidate.split()]
            if not any(w in _IGNORED_DEST_WORDS for w in words):
                data["destination"] = candidate
        if "destination" not in data:
            trip_match = re.search(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+trip\b", text)
            if trip_match:
                candidate = trip_match.group(1).strip()
                words = [w.lower() for w in candidate.split()]
                if not any(w in (_IGNORED_DEST_WORDS | {"plan", "night", "nights", "travel"}) for w in words):
                    data["destination"] = candidate

        # Extract explicit requested duration (e.g. "5-day", "5 days") without inventing dates
        dur_match = re.search(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ]?days?\b",
            text,
            re.I,
        )
        if dur_match:
            parsed_dur = _to_int_token(dur_match.group(1))
            if parsed_dur and parsed_dur >= 1:
                data["duration_days"] = parsed_dur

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
                # Handle same-month shorthand like "January 10 to 14, 2027"
                same_month_range = re.search(
                    rf"\b({_MONTH_NAMES})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:to|-|through|until)\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})\b",
                    text,
                    re.I,
                )
                if same_month_range:
                    m1, d1, d2, y1 = same_month_range.groups()
                    start_iso = _parse_natural_date(m1, d1, y1)
                    end_iso = _parse_natural_date(m1, d2, y1)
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
                    else:
                        # Handle same-month DMY shorthand like "10 to 14 January 2027"
                        dmy_same = re.search(
                            rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:to|-|through|until)\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES})\s*,?\s*(\d{{4}})\b",
                            text,
                            re.I,
                        )
                        if dmy_same:
                            d1, d2, m1, y1 = dmy_same.groups()
                            start_iso = _parse_natural_date(m1, d1, y1)
                            end_iso = _parse_natural_date(m1, d2, y1)
                            if start_iso and end_iso:
                                data["start_date"] = start_iso
                                data["end_date"] = end_iso

        pax = extract_traveller_details(text)
        if pax["adults"] is not None:
            data["adults"] = pax["adults"]
        if pax["children"] is not None:
            data["children"] = pax["children"]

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


def _has_valid_tool_calls(msg: AIMessage) -> bool:
    """Return True when an AIMessage contains at least one structurally valid tool call."""
    calls = getattr(msg, "tool_calls", None)
    if not isinstance(calls, list) or not calls:
        return False
    for call in calls:
        if not isinstance(call, dict):
            return False
        name = call.get("name")
        args = call.get("args")
        if not isinstance(name, str) or not name.strip():
            return False
        if not isinstance(args, dict):
            return False
    return True


def invoke_llm_with_retry(
    llm: Any,
    messages: list[BaseMessage],
    *,
    config: Any | None = None,
    sleep_fn: Any | None = None,
) -> AIMessage:
    """Invoke an LLM with bounded retry for transient failures only.

    Validates that the response contains usable text or at least one valid tool
    call (tool-call-only AIMessage instances are valid). Never retries
    authentication, permission, or invalid-argument errors.
    """
    import time

    from app.retry import RetryConfig, retry_call

    retry_cfg = config if isinstance(config, RetryConfig) else RetryConfig.from_env()
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    response = retry_call(
        lambda: llm.invoke(messages),
        operation_name="llm_invoke",
        config=retry_cfg,
        idempotent=True,
        sleep_fn=sleeper,
    )
    if response is None:
        raise ValueError("LLM returned an empty (None) response.")
    if isinstance(response, AIMessage):
        text = extract_text_content(response.content)
        has_valid_calls = _has_valid_tool_calls(response)
        raw_calls = getattr(response, "tool_calls", None)
        if raw_calls and not has_valid_calls:
            raise ValueError("LLM returned invalid tool call payload.")
        if not text and not has_valid_calls:
            raise ValueError("LLM returned an empty AIMessage with no text or tool calls.")
        return response
    if isinstance(response, BaseModel):
        content = extract_text_content(response)
        if content:
            return AIMessage(content=content)
        raise ValueError(f"LLM returned empty structured response: {type(response).__name__}.")
    if isinstance(response, (str, dict, list)):
        content = extract_text_content(response)
        if not content:
            raise ValueError(f"LLM returned empty response of type: {type(response).__name__}.")
        return AIMessage(content=content)
    raise ValueError(f"LLM returned unsupported response type: {type(response).__name__}.")
