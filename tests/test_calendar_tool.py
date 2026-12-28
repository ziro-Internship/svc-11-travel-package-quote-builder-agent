from pathlib import Path

from app.tools.calendar_tool import CalendarStore, create_calendar_event_data
from app.tools.messaging import ApprovalRecord, ApprovalRegistry


def test_valid_mock_all_day_calendar_event_and_ics_export(tmp_path: Path):
    store = CalendarStore()
    res = create_calendar_event_data(
        title="Munnar Family Trip",
        start_date="2027-01-10",
        end_date="2027-01-14",
        timezone_name="Asia/Kolkata",
        quote_id="QTE001",
        description="5-day Munnar itinerary",
        target="local",
        export_ics_dir=tmp_path,
        calendar_store=store,
    )
    assert res["status"] == "created"
    assert res["simulated"] is True
    assert res["all_day"] is True
    # Exclusive DTEND per RFC 5545
    assert res["exclusive_end_date"] == "2027-01-15"
    ics_path = Path(res["ics_path"])
    assert ics_path.is_file()
    content = ics_path.read_text(encoding="utf-8")
    assert "DTSTART;VALUE=DATE:20270110" in content
    assert "DTEND;VALUE=DATE:20270115" in content


def test_invalid_travel_dates_rejected():
    store = CalendarStore()
    res = create_calendar_event_data(
        title="Backwards Trip",
        start_date="2027-01-14",
        end_date="2027-01-10",
        calendar_store=store,
    )
    assert res["status"] == "error"
    assert "precede" in res["error"].lower()


def test_timezone_handling_asia_kolkata():
    store = CalendarStore()
    res = create_calendar_event_data(
        title="Tea Museum Visit",
        start_date="2027-01-11",
        end_date="2027-01-11",
        start_time="09:30",
        end_time="11:30",
        timezone_name="Asia/Kolkata",
        calendar_store=store,
    )
    assert res["status"] == "created"
    assert res["timezone"] == "Asia/Kolkata"
    assert res["start_datetime"].endswith("+05:30")
    assert res["end_datetime"].endswith("+05:30")

    bad_tz = create_calendar_event_data(
        title="Bad TZ",
        start_date="2027-01-11",
        end_date="2027-01-11",
        timezone_name="Invalid/Timezone",
        calendar_store=store,
    )
    assert bad_tz["status"] == "error"


def test_unauthorized_external_calendar_action_blocked():
    store = CalendarStore()
    reg = ApprovalRegistry()
    blocked = create_calendar_event_data(
        title="Munnar Trip",
        start_date="2027-01-10",
        end_date="2027-01-14",
        quote_id="QTE001",
        target="external",
        approval_registry=reg,
        calendar_store=store,
    )
    assert blocked["status"] == "blocked"
    assert blocked["created"] is False

    reg.record(
        ApprovalRecord(
            quote_id="QTE001",
            approved_version=1,
            status="Approved",
            recipient_id="SYNTHETIC_CUST_001",
            pdf_path="outputs/QTE001_v1.pdf",
            approved_by="manager_1",
            calendar_approved=True,
        )
    )
    allowed = create_calendar_event_data(
        title="Munnar Trip",
        start_date="2027-01-10",
        end_date="2027-01-14",
        quote_id="QTE001",
        target="external",
        approval_registry=reg,
        calendar_store=store,
    )
    assert allowed["status"] == "created"


def test_duplicate_calendar_event_prevented():
    store = CalendarStore()
    first = create_calendar_event_data(
        title="Munnar Family Trip",
        start_date="2027-01-10",
        end_date="2027-01-14",
        quote_id="QTE001",
        calendar_store=store,
    )
    second = create_calendar_event_data(
        title="Munnar Family Trip",
        start_date="2027-01-10",
        end_date="2027-01-14",
        quote_id="QTE001",
        calendar_store=store,
    )
    assert first["status"] == "created"
    assert second["status"] == "duplicate_prevented"
    assert second["duplicate"] is True
