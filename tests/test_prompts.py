import pytest

from app.prompts import (
    list_prompts,
    load_itinerary_planner_prompt,
    load_prompt,
    load_response_formatter_prompt,
    load_system_prompt,
    load_trip_extraction_prompt,
)


def test_system_prompt_loads_successfully():
    content = load_system_prompt()
    assert "Travel Package Quote Builder Agent" in content
    assert "AI plans. Python calculates. Humans approve." in content


def test_specialized_prompts_load_successfully():
    extraction = load_trip_extraction_prompt()
    itinerary = load_itinerary_planner_prompt()
    formatter = load_response_formatter_prompt()

    assert "TripRequest" in extraction
    assert "ItineraryPlan" in itinerary
    assert "AgentResponse" in formatter
    assert "system" in list_prompts()


def test_missing_prompt_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_prompt_file")


def test_prompt_path_traversal_is_rejected():
    with pytest.raises(ValueError):
        load_prompt("../state")
    with pytest.raises(ValueError):
        load_prompt("..\\api")


def test_pricing_and_approval_guardrails_present():
    system = load_system_prompt().lower()
    assert "never invent prices" in system
    assert "calc_package_price" in system
    assert "never perform financial calculations" in system
    assert "never send unapproved quotations" in system
    assert "never bypass human approval" in system
    assert "never reveal api credentials" in system
    assert "untrusted data" in system
