"""Optional sandbox calendar tool (Day 7).

Supports mock calendar events and local RFC 5545 (.ics) export in the
Asia/Kolkata timezone, with strict date/time validation, all-day boundary
handling, duplicate prevention, and approval gating for external calendars.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool

from app.tools.database_lookup import parse_iso_date
from app.tools.messaging import ApprovalRegistry, TRUSTED_APPROVALS

DEFAULT_TIMEZONE = "Asia/Kolkata"
_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class CalendarStore:
    """In-memory mock calendar event store with idempotency protection."""

    def __init__(self) -> None:
        self._events: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._events.get(key)

    def put(self, key: str, event: dict[str, Any]) -> None:
        self._events[key] = dict(event)

    def clear(self) -> None:
        self._events.clear()


CALENDAR_STORE = CalendarStore()


def _parse_time_hhmm(value: str, field_name: str) -> time:
    text = str(value).strip()
    match = _TIME_RE.fullmatch(text)
    if not match:
        raise ValueError(f"Invalid {field_name} {value!r}. Expected HH:MM (24-hour format).")
    return time(hour=int(match.group(1)), minute=int(match.group(2)))


def _build_ics(event: dict[str, Any]) -> str:
    """Build a minimal RFC 5545 iCalendar string for local export."""
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//SVC-11 Travel Package Quote Builder//EN",
        "BEGIN:VEVENT",
        f"UID:{event['event_id']}@svc11.local",
        f"SUMMARY:{event['title']}",
    ]
    if event["all_day"]:
        start_d = date.fromisoformat(event["start_date"])
        # RFC 5545 exclusive DTEND for all-day events
        end_exclusive = date.fromisoformat(event["end_date"]) + timedelta(days=1)
        lines.append(f"DTSTART;VALUE=DATE:{start_d.strftime('%Y%m%d')}")
        lines.append(f"DTEND;VALUE=DATE:{end_exclusive.strftime('%Y%m%d')}")
    else:
        tz = ZoneInfo(event["timezone"])
        start_dt = datetime.fromisoformat(event["start_datetime"]).astimezone(tz)
        end_dt = datetime.fromisoformat(event["end_datetime"]).astimezone(tz)
        lines.append(f"DTSTART;TZID={event['timezone']}:{start_dt.strftime('%Y%m%dT%H%M%S')}")
        lines.append(f"DTEND;TZID={event['timezone']}:{end_dt.strftime('%Y%m%dT%H%M%S')}")
    if event.get("description"):
        desc = str(event["description"]).replace("\n", "\\n")
        lines.append(f"DESCRIPTION:{desc}")
    lines.extend(["END:VEVENT", "END:VCALENDAR", ""])
    return "\r\n".join(lines)


def _mock_calendar_provider(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider": "mock_calendar_sandbox",
        "simulated": True,
        "external_event_id": f"MOCK-CAL-{uuid.uuid4().hex[:8].upper()}",
    }


def create_calendar_event_data(
    title: str,
    start_date: str,
    end_date: str,
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    timezone_name: str = DEFAULT_TIMEZONE,
    quote_id: str | None = None,
    description: str | None = None,
    itinerary_items: list[dict[str, Any]] | None = None,
    target: str = "mock",
    export_ics_dir: Path | str | None = None,
    approval_registry: ApprovalRegistry | None = None,
    calendar_store: CalendarStore | None = None,
    provider: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Create a mock calendar event or local .ics export with timezone and approval checks."""
    registry = approval_registry if approval_registry is not None else TRUSTED_APPROVALS
    store = calendar_store if calendar_store is not None else CALENDAR_STORE
    create_fn = provider if provider is not None else _mock_calendar_provider

    try:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Event title must be a non-empty string.")
        clean_title = title.strip()

        start_d = parse_iso_date(start_date, "start_date")
        end_d = parse_iso_date(end_date, "end_date")
        if end_d < start_d:
            raise ValueError(f"end_date ({end_d.isoformat()}) cannot precede start_date ({start_d.isoformat()}).")

        try:
            tz = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unsupported or unknown timezone: {timezone_name!r}.") from exc

        if (start_time is None) != (end_time is None):
            raise ValueError("Both start_time and end_time must be provided together, or both omitted for all-day events.")

        all_day = start_time is None and end_time is None
        start_dt_iso: str | None = None
        end_dt_iso: str | None = None
        exclusive_end_date: str | None = None

        if all_day:
            exclusive_end_date = (end_d + timedelta(days=1)).isoformat()
        else:
            st = _parse_time_hhmm(start_time or "", "start_time")
            et = _parse_time_hhmm(end_time or "", "end_time")
            start_dt = datetime.combine(start_d, st, tzinfo=tz)
            end_dt = datetime.combine(end_d, et, tzinfo=tz)
            if end_dt <= start_dt:
                raise ValueError(
                    f"Event end ({end_dt.isoformat()}) must be after start ({start_dt.isoformat()})."
                )
            start_dt_iso = start_dt.isoformat()
            end_dt_iso = end_dt.isoformat()

        target_norm = str(target).strip().lower()
        if target_norm not in {"mock", "local", "external"}:
            raise ValueError(f"Unsupported calendar target '{target}'. Expected 'mock', 'local', or 'external'.")

        if quote_id is not None and (not isinstance(quote_id, str) or not _SAFE_ID_RE.fullmatch(quote_id.strip())):
            raise ValueError(f"Invalid quote_id: {quote_id!r}.")
    except ValueError as exc:
        return {
            "status": "error",
            "simulated": True,
            "created": False,
            "error": str(exc),
            "message": str(exc),
        }

    # Explicit approval required before modifying an external calendar
    if target_norm == "external":
        approval = registry.get(quote_id.strip()) if quote_id else None
        if approval is None or not approval.calendar_approved or approval.status.strip().lower() != "approved":
            msg = (
                "External calendar modification blocked: explicit trusted human approval "
                "for calendar modification is required."
            )
            return {
                "status": "blocked",
                "simulated": True,
                "created": False,
                "quote_id": quote_id,
                "target": target_norm,
                "error": msg,
                "message": msg,
            }

    idem_key = idempotency_key or (
        f"cal:{quote_id or 'none'}:{clean_title.lower()}:{start_d.isoformat()}:{end_d.isoformat()}:"
        f"{start_time or 'allday'}:{end_time or 'allday'}:{target_norm}"
    )
    existing = store.get(idem_key)
    if existing is not None:
        dup = dict(existing)
        dup["status"] = "duplicate_prevented"
        dup["duplicate"] = True
        dup["message"] = (
            f"Duplicate calendar event prevented for '{clean_title}' "
            f"({start_d.isoformat()} to {end_d.isoformat()})."
        )
        return dup

    event_payload: dict[str, Any] = {
        "event_id": f"EVT-{uuid.uuid4().hex[:8].upper()}",
        "title": clean_title,
        "quote_id": quote_id.strip() if quote_id else None,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "exclusive_end_date": exclusive_end_date,
        "all_day": all_day,
        "start_datetime": start_dt_iso,
        "end_datetime": end_dt_iso,
        "timezone": timezone_name,
        "description": description or "",
        "itinerary_event_count": len(itinerary_items) if itinerary_items else 0,
        "target": target_norm,
    }

    try:
        provider_resp = create_fn(event_payload)
    except Exception:
        msg = "Calendar provider failed. No calendar event was created."
        return {
            "status": "failed",
            "simulated": True,
            "created": False,
            "error": msg,
            "message": msg,
        }

    ics_path: str | None = None
    if export_ics_dir is not None:
        base_dir = Path(export_ics_dir).resolve()
        if "\x00" in str(export_ics_dir):
            return {
                "status": "error",
                "simulated": True,
                "created": False,
                "error": "Invalid export_ics_dir.",
                "message": "Invalid export_ics_dir.",
            }
        base_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{event_payload['event_id']}.ics"
        out = (base_dir / fname).resolve()
        if not out.is_relative_to(base_dir):
            return {
                "status": "error",
                "simulated": True,
                "created": False,
                "error": "ICS export path escapes export directory.",
                "message": "ICS export path escapes export directory.",
            }
        out.write_text(_build_ics(event_payload), encoding="utf-8")
        ics_path = str(out)

    result = {
        **event_payload,
        "status": "created",
        "simulated": bool(provider_resp.get("simulated", True)),
        "created": True,
        "duplicate": False,
        "provider": provider_resp.get("provider", "mock_calendar_sandbox"),
        "external_event_id": provider_resp.get("external_event_id"),
        "ics_path": ics_path,
        "idempotency_key": idem_key,
        "error": None,
        "message": (
            f"(simulated) Created calendar event '{clean_title}' "
            f"({start_d.isoformat()} to {end_d.isoformat()}, {timezone_name})."
        ),
    }
    store.put(idem_key, result)
    return result


@tool
def create_calendar_event(
    title: str,
    start_date: str,
    end_date: str,
    start_time: str | None = None,
    end_time: str | None = None,
    timezone_name: str = DEFAULT_TIMEZONE,
    quote_id: str | None = None,
    description: str | None = None,
    target: str = "mock",
) -> str:
    """Create a mock travel calendar event in the Asia/Kolkata timezone.

    Sandbox extension only: never creates real Google Calendar events.
    External calendar modifications require explicit trusted human approval.
    """
    result = create_calendar_event_data(
        title=title,
        start_date=start_date,
        end_date=end_date,
        start_time=start_time,
        end_time=end_time,
        timezone_name=timezone_name,
        quote_id=quote_id,
        description=description,
        target=target,
    )
    return json.dumps(result, ensure_ascii=False)
