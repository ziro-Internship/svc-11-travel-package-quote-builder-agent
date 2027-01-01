"""Pydantic structured output schemas for the Travel Package Quote Builder Agent (Day 8).

All trip extraction, itinerary planning, clarification, and final response
payloads are validated here. Trip duration and nights are computed
deterministically from validated dates—never guessed by the LLM.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SUPPORTED_CURRENCIES = frozenset({"INR"})
QuotationStatus = Literal[
    "Clarification Needed",
    "Draft",
    "Pending Approval",
    "Approved",
    "Rejected",
    "Sent",
    "Error",
]


class TripRequest(BaseModel):
    """Structured customer travel requirements extracted from natural language.

    Optional fields are explicitly represented as `None` when missing and
    recorded in `missing_fields` rather than fabricated.
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    destination: str | None = Field(
        default=None,
        description="Requested destination name or ID, or null if missing.",
    )
    start_date: date | None = Field(
        default=None,
        description="Trip start date (YYYY-MM-DD), or null if missing.",
    )
    end_date: date | None = Field(
        default=None,
        description="Trip end date (YYYY-MM-DD), or null if missing.",
    )
    duration_days: int | None = Field(
        default=None,
        ge=1,
        description="Deterministically computed total trip days from start_date and end_date.",
    )
    nights: int | None = Field(
        default=None,
        ge=0,
        description="Deterministically computed accommodation nights from start_date and end_date.",
    )
    adults: int | None = Field(
        default=None,
        ge=1,
        description="Number of adult travellers (>= 1), or null if missing.",
    )
    children: int | None = Field(
        default=None,
        ge=0,
        description="Number of child travellers (>= 0), or null if unspecified.",
    )
    budget: Decimal | None = Field(
        default=None,
        gt=0,
        description="Total customer budget constraint (> 0), or null if missing.",
    )
    currency: str = Field(
        default="INR",
        description="3-letter ISO currency code. Currently only INR is supported.",
    )
    hotel_category: str | None = Field(
        default=None,
        description="Preferred hotel category (e.g. '3-Star', '4-Star'), or null.",
    )
    transport_preference: str | None = Field(
        default=None,
        description="Preferred vehicle type (e.g. 'Sedan', 'SUV'), or null.",
    )
    special_requirements: str | None = Field(
        default=None,
        description="Additional customer requirements or preferences, or null.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Explicit list of missing required fields needing clarification.",
    )

    @field_validator("destination", "hotel_category", "transport_preference", "special_requirements", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("adults", "children", mode="before")
    @classmethod
    def _reject_bool_counts(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Traveller count cannot be a boolean.")
        return value

    @field_validator("budget", mode="after")
    @classmethod
    def _reject_non_finite_budget(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not value.is_finite():
            raise ValueError("Budget must be a finite positive number.")
        return value

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        code = value.strip().upper()
        if code not in SUPPORTED_CURRENCIES:
            supported = ", ".join(sorted(SUPPORTED_CURRENCIES))
            raise ValueError(f"Unsupported currency '{code}'. Supported currencies: {supported}.")
        return code

    @model_validator(mode="after")
    def _validate_dates_and_missing(self) -> TripRequest:
        if self.start_date is not None and self.end_date is not None:
            if self.end_date < self.start_date:
                raise ValueError(
                    f"end_date ({self.end_date.isoformat()}) cannot be before "
                    f"start_date ({self.start_date.isoformat()})."
                )
            # Deterministic computation overrides any LLM-supplied values
            self.nights = (self.end_date - self.start_date).days
            self.duration_days = self.nights + 1

        required_missing: list[str] = []
        for field_name in ("destination", "start_date", "end_date", "adults"):
            if getattr(self, field_name) is None:
                required_missing.append(field_name)

        # Preserve any additional caller-supplied missing fields without duplicates
        merged: list[str] = []
        for item in [*required_missing, *self.missing_fields]:
            if item and item not in merged:
                merged.append(item)
        self.missing_fields = merged
        return self

    @property
    def is_complete(self) -> bool:
        """True when all mandatory fields for rate search are present."""
        return (
            self.destination is not None
            and self.start_date is not None
            and self.end_date is not None
            and self.adults is not None
        )


class ItineraryDay(BaseModel):
    """A single day in a structured travel itinerary."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    day_number: int = Field(ge=1, description="Sequential travel day number starting at 1.")
    travel_date: date | None = Field(default=None, description="Calendar date for this day.")
    title: str = Field(min_length=1, description="Short summary title for the day.")
    activities: list[str] = Field(
        default_factory=list,
        description="Ordered activities for the day.",
    )
    attraction_ids: list[str] = Field(
        default_factory=list,
        description="Authoritative attraction_id references from sightseeing tool results.",
    )
    transport_required: bool = Field(
        default=True,
        description="Whether ground transport is required on this day.",
    )
    notes: str | None = Field(
        default=None,
        description="Opening-hour notes, synthetic data caveats, or pacing guidance.",
    )


class ItineraryPlan(BaseModel):
    """Validated multi-day itinerary plan grounded in retrieved sightseeing data."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    destination: str = Field(min_length=1)
    start_date: date | None = None
    end_date: date | None = None
    duration_days: int = Field(ge=1)
    days: list[ItineraryDay] = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    synthetic_data_notice: str = Field(
        default=(
            "Attraction details, timings, and entry fees come from synthetic test data "
            "and must not be treated as verified real-world schedules."
        )
    )

    @model_validator(mode="after")
    def _validate_days(self) -> ItineraryPlan:
        if self.start_date is not None and self.end_date is not None:
            if self.end_date < self.start_date:
                raise ValueError(
                    f"end_date ({self.end_date.isoformat()}) cannot be before "
                    f"start_date ({self.start_date.isoformat()})."
                )
            expected_days = (self.end_date - self.start_date).days + 1
            if self.duration_days != expected_days:
                raise ValueError(
                    f"duration_days ({self.duration_days}) does not match "
                    f"date range ({expected_days} days)."
                )

        day_numbers = [d.day_number for d in self.days]
        if len(day_numbers) != len(set(day_numbers)):
            raise ValueError(f"Duplicate day_number entries found: {day_numbers}.")
        expected_seq = list(range(1, len(self.days) + 1))
        if day_numbers != expected_seq:
            raise ValueError(
                f"Itinerary day numbers must be sequential starting at 1 "
                f"(expected {expected_seq}, got {day_numbers})."
            )
        if len(self.days) != self.duration_days:
            raise ValueError(
                f"Itinerary contains {len(self.days)} day(s), "
                f"but duration_days is {self.duration_days}."
            )
        return self


class ClarificationResponse(BaseModel):
    """Structured response requesting missing travel details from the customer."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    missing_fields: list[str] = Field(min_length=1)
    questions: list[str] = Field(min_length=1)
    message: str = Field(min_length=1)
    known_details: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Structured customer-facing response grounded in validated tool outputs."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    summary: str = Field(min_length=1)
    status: QuotationStatus = Field(default="Draft")
    missing_fields: list[str] = Field(default_factory=list)
    unavailable_options: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_human_approval: bool = Field(default=True)
    synthetic_data_notice: str = Field(
        default=(
            "Rates and attraction details are retrieved from synthetic datasets "
            "for demonstration and do not guarantee real-world availability."
        )
    )


__all__ = [
    "AgentResponse",
    "ClarificationResponse",
    "ItineraryDay",
    "ItineraryPlan",
    "QuotationStatus",
    "SUPPORTED_CURRENCIES",
    "TripRequest",
]
