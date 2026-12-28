from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.llm import OfflineLLM
from app.schemas import (
    AgentResponse,
    ClarificationResponse,
    ItineraryDay,
    ItineraryPlan,
    TripRequest,
)
from app.tool_executor import extract_structured_output
from langchain_core.messages import HumanMessage


def test_valid_trip_request_is_accepted():
    req = TripRequest(
        destination="Munnar",
        start_date=date(2027, 1, 10),
        end_date=date(2027, 1, 14),
        adults=4,
        children=1,
        budget=Decimal("60000"),
        currency="inr",
        hotel_category="3-Star",
        transport_preference="SUV",
        special_requirements="Breakfast included",
    )
    assert req.currency == "INR"
    assert req.adults == 4
    assert req.children == 1
    assert req.is_complete is True
    assert req.missing_fields == []


def test_invalid_traveller_count_is_rejected():
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", adults=0)
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", adults=-2)
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", adults=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", adults=2, children=-1)


def test_invalid_date_range_is_rejected():
    with pytest.raises(ValidationError):
        TripRequest(
            destination="Munnar",
            start_date=date(2027, 1, 14),
            end_date=date(2027, 1, 10),
            adults=2,
        )


def test_missing_information_is_preserved():
    req = TripRequest(destination="Munnar")
    assert req.start_date is None
    assert req.end_date is None
    assert req.adults is None
    assert req.budget is None
    assert req.is_complete is False
    assert "start_date" in req.missing_fields
    assert "end_date" in req.missing_fields
    assert "adults" in req.missing_fields


def test_invalid_budget_and_currency_rejected():
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", budget=Decimal("0"))
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", budget=Decimal("-500"))
    with pytest.raises(ValidationError):
        TripRequest(destination="Munnar", currency="USD")


def test_trip_duration_and_nights_calculated_deterministically():
    req = TripRequest(
        destination="Munnar",
        start_date=date(2027, 1, 10),
        end_date=date(2027, 1, 14),
        adults=4,
        # Even if an LLM passes wrong numbers, model overrides deterministically
        duration_days=99,
        nights=98,
    )
    assert req.nights == 4
    assert req.duration_days == 5


def test_itinerary_plan_validates_day_numbers():
    valid_plan = ItineraryPlan(
        destination="Munnar",
        start_date=date(2027, 1, 10),
        end_date=date(2027, 1, 11),
        duration_days=2,
        days=[
            ItineraryDay(day_number=1, travel_date=date(2027, 1, 10), title="Arrival"),
            ItineraryDay(day_number=2, travel_date=date(2027, 1, 11), title="Sightseeing", attraction_ids=["ATT001"]),
        ],
    )
    assert len(valid_plan.days) == 2

    with pytest.raises(ValidationError):
        ItineraryPlan(
            destination="Munnar",
            duration_days=2,
            days=[
                ItineraryDay(day_number=1, title="Arrival"),
                ItineraryDay(day_number=3, title="Skipped day"),
            ],
        )


def test_clarification_and_agent_response_and_offline_extraction():
    clar = ClarificationResponse(
        missing_fields=["start_date", "end_date"],
        questions=["What are your travel dates?"],
        message="Please share your travel dates.",
    )
    assert clar.missing_fields == ["start_date", "end_date"]

    resp = AgentResponse(summary="Draft quote ready for review.", status="Draft")
    assert resp.requires_human_approval is True

    extracted = extract_structured_output(
        OfflineLLM(),
        TripRequest,
        [HumanMessage(content="4 adults trip to Munnar from 2027-01-10 to 2027-01-14 with 3-star hotel and SUV budget 60000")],
    )
    assert extracted.destination == "Munnar"
    assert extracted.adults == 4
    assert extracted.duration_days == 5
    assert extracted.nights == 4
    assert extracted.hotel_category == "3-Star"
    assert extracted.transport_preference == "SUV"
