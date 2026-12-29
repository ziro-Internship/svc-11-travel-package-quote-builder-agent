"""Day 4: Synthetic data generator for SVC-11 Travel Package Quote Builder Agent.

Generates all 8 interconnected CSV datasets defined in DATA_SCHEMA.md and
app/tools/database_lookup.py (`APPROVED_DATASETS`):

    - destinations.csv      (10 records)
    - trip_requests.csv     (100 records)
    - hotel_rates.csv       (100 records)
    - transport_rates.csv   (60 records)
    - sightseeing.csv       (80 records)
    - pricing_rules.csv     (5 records)
    - quotations.csv        (50 records)
    - itinerary.csv         (250 records)
    Total: 655 synthetic records.

Uses:
    - Faker("en_IN") with fixed seed 42 for reproducible Indian customer names & dates
    - random.seed(42) for controlled selections and synthetic rate ranges
    - Optional live LLM generation via app.llm.get_llm() ONLY for natural-language
      fields (customer travel enquiries), with deterministic template fallback
    - Deterministic pricing via app.tools.price_calculator.calc_package_price_data
      for all quotation financial amounts (the LLM never calculates prices)

Usage:
    python scripts/generate_data.py --seed 42 --llm-limit 10
    python scripts/generate_data.py --seed 42 --llm-limit 0   # template-only offline
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import random
import re
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from faker import Faker
from langchain_core.messages import HumanMessage, SystemMessage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm import get_llm, get_llm_mode
from app.tools.database_lookup import APPROVED_DATASETS
from app.tools.price_calculator import calc_package_price_data

DATA_DIR = PROJECT_ROOT / "data"
METADATA_PATH = DATA_DIR / "generation_metadata.json"

# ---------------------------------------------------------------------------
# Controlled prompt templates used for LLM-assisted natural-language fields
# ---------------------------------------------------------------------------
ENQUIRY_SYSTEM_PROMPT = (
    "You generate realistic, concise synthetic customer travel enquiries for an Indian "
    "travel agency test dataset. Write strictly in plain English (1 to 2 sentences). "
    "Preserve every provided structured attribute verbatim (destination, traveller counts, "
    "start_date, end_date, duration_days, hotel_category, transport_preference, and budget "
    "in INR). Do not invent prices, discounts, phone numbers, email addresses, or extra "
    "travellers. Do not use markdown or bullet points."
)

ENQUIRY_USER_PROMPT_TEMPLATE = (
    "Write a natural-language travel enquiry from a fictional Indian customer matching "
    "these exact attributes:\n"
    "- Destination: {destination_name} ({state})\n"
    "- Start Date: {start_date}\n"
    "- End Date: {end_date}\n"
    "- Duration: {duration_days} days / {nights} nights\n"
    "- Adults: {adults}\n"
    "- Children: {children}\n"
    "- Budget: INR {budget}\n"
    "- Hotel Category: {hotel_category}\n"
    "- Transport Preference: {transport_preference}\n"
    "- Special Requirements: {special_requirements}\n"
    "Output only the enquiry text."
)

# ---------------------------------------------------------------------------
# Controlled master reference data (10 Indian destinations, 80 attractions)
# ---------------------------------------------------------------------------
DESTINATIONS: list[dict[str, str]] = [
    {
        "destination_id": "DST001",
        "destination_name": "Munnar",
        "state": "Kerala",
        "country": "India",
        "destination_type": "Hill Station",
        "recommended_days": "3",
        "best_season": "Sep-Mar",
        "description": "Tea plantations, misty hills, dams, and scenic viewpoints in the Western Ghats.",
        "is_active": "True",
    },
    {
        "destination_id": "DST002",
        "destination_name": "Alleppey",
        "state": "Kerala",
        "country": "India",
        "destination_type": "Backwaters",
        "recommended_days": "2",
        "best_season": "Oct-Mar",
        "description": "Tranquil backwater canals, lagoon cruises, beaches, and traditional houseboat stays.",
        "is_active": "True",
    },
    {
        "destination_id": "DST003",
        "destination_name": "Goa",
        "state": "Goa",
        "country": "India",
        "destination_type": "Beach",
        "recommended_days": "4",
        "best_season": "Nov-Feb",
        "description": "Coastal beaches, heritage forts, vibrant markets, and water-front leisure.",
        "is_active": "True",
    },
    {
        "destination_id": "DST004",
        "destination_name": "Ooty",
        "state": "Tamil Nadu",
        "country": "India",
        "destination_type": "Hill Station",
        "recommended_days": "3",
        "best_season": "Oct-Jun",
        "description": "Botanical gardens, lakes, Nilgiri mountain rail views, and cool hill retreats.",
        "is_active": "True",
    },
    {
        "destination_id": "DST005",
        "destination_name": "Jaipur",
        "state": "Rajasthan",
        "country": "India",
        "destination_type": "Heritage",
        "recommended_days": "3",
        "best_season": "Oct-Mar",
        "description": "Historic forts, royal palaces, observatories, and traditional Rajasthani bazaars.",
        "is_active": "True",
    },
    {
        "destination_id": "DST006",
        "destination_name": "Manali",
        "state": "Himachal Pradesh",
        "country": "India",
        "destination_type": "Hill Station",
        "recommended_days": "4",
        "best_season": "Oct-Jun",
        "description": "Alpine valleys, snow-capped peaks, cedar forests, and adventure sightseeing.",
        "is_active": "True",
    },
    {
        "destination_id": "DST007",
        "destination_name": "Coorg",
        "state": "Karnataka",
        "country": "India",
        "destination_type": "Hill Station",
        "recommended_days": "3",
        "best_season": "Oct-Apr",
        "description": "Coffee estates, waterfalls, forested hills, and peaceful nature trails.",
        "is_active": "True",
    },
    {
        "destination_id": "DST008",
        "destination_name": "Udaipur",
        "state": "Rajasthan",
        "country": "India",
        "destination_type": "Heritage",
        "recommended_days": "3",
        "best_season": "Sep-Mar",
        "description": "Lakeside palaces, historic ghats, cultural museums, and sunset boat rides.",
        "is_active": "True",
    },
    {
        "destination_id": "DST009",
        "destination_name": "Darjeeling",
        "state": "West Bengal",
        "country": "India",
        "destination_type": "Hill Station",
        "recommended_days": "3",
        "best_season": "Oct-Apr",
        "description": "Himalayan sunrise viewpoints, tea gardens, monasteries, and heritage railway.",
        "is_active": "True",
    },
    {
        "destination_id": "DST010",
        "destination_name": "Kodaikanal",
        "state": "Tamil Nadu",
        "country": "India",
        "destination_type": "Hill Station",
        "recommended_days": "3",
        "best_season": "Oct-Jun",
        "description": "Star-shaped hill lake, pine forests, misty cliffs, and tranquil viewpoints.",
        "is_active": "True",
    },
]

ATTRACTION_CATALOG: dict[str, list[tuple[str, str, str, str, str, str, str, str]]] = {
    # (name, type, duration_hrs, adult_fee, child_fee, open, close, desc)
    "DST001": [
        ("Tea Museum", "Cultural", "2", "150", "75", "09:00", "17:00", "Synthetic entry describing tea-processing heritage and tasting exhibits."),
        ("Mattupetty Dam", "Nature", "2", "50", "25", "09:30", "17:00", "Scenic reservoir surrounded by rolling hills with optional boating."),
        ("Eravikulam National Park", "Wildlife", "3", "200", "150", "08:00", "16:00", "Mountain park noted for grasslands and guided viewpoint shuttles."),
        ("Top Station Viewpoint", "Nature", "2", "40", "20", "06:00", "18:00", "Elevated ridge viewpoint overlooking valley clouds and tea slopes."),
        ("Echo Point", "Nature", "1.5", "30", "15", "07:00", "18:00", "Lakeside viewpoint popular for short walks and scenic stops."),
        ("Kundala Lake", "Nature", "1.5", "50", "25", "09:00", "17:00", "Quiet hill lake nestled amid eucalyptus groves and gardens."),
        ("Pothamedu Viewpoint", "Nature", "1", "0", "0", "06:00", "18:30", "Open hillside overlook showing coffee, tea, and cardamom estates."),
        ("Rose Garden Munnar", "Leisure", "1.5", "60", "30", "09:00", "17:00", "Terraced flower garden showcasing seasonal blooms and spice plants."),
    ],
    "DST002": [
        ("Backwater Houseboat Cruise", "Nature", "3", "500", "250", "09:00", "17:30", "Guided day cruise through palm-lined canals and village waterways."),
        ("Alappuzha Beach", "Beach", "2", "0", "0", "06:00", "19:00", "Public coastal shoreline featuring sunset views and historic pier."),
        ("Marari Beach", "Beach", "2.5", "0", "0", "06:00", "19:00", "Calm sandy stretch ideal for relaxed family walks."),
        ("Vembanad Lake Point", "Nature", "2", "100", "50", "08:00", "18:00", "Expansive lagoon viewpoint offering tranquil water panoramas."),
        ("Pathiramanal Island", "Wildlife", "2", "120", "60", "08:30", "17:00", "Small backwater island known for birdwatching and nature trails."),
        ("Revi Karunakaran Museum", "Cultural", "1.5", "200", "100", "09:30", "17:00", "Private museum displaying decorative art and regional artifacts."),
        ("Alappuzha Lighthouse", "Heritage", "1", "50", "25", "09:00", "17:00", "Historic coastal tower with panoramic sea and town views."),
        ("Punnamada Lake Promenade", "Leisure", "1.5", "0", "0", "06:30", "19:00", "Lakeside walkway famed as the venue for seasonal boat races."),
    ],
    "DST003": [
        ("Baga Beach", "Beach", "3", "0", "0", "06:00", "20:00", "Popular coastal beach with cafés, water-front walks, and sunsets."),
        ("Calangute Beach", "Beach", "2.5", "0", "0", "06:00", "20:00", "Expansive sandy beach suited for families and leisure visits."),
        ("Fort Aguada", "Heritage", "2", "50", "25", "09:00", "17:30", "Seventeenth-century coastal fort overlooking the Arabian Sea."),
        ("Basilica of Bom Jesus", "Heritage", "1.5", "0", "0", "09:00", "18:30", "Historic baroque church recognized for its architecture and museum."),
        ("Chapora Fort View", "Heritage", "1.5", "0", "0", "08:00", "18:00", "Hilltop fort ruins offering wide views over coastal beaches."),
        ("Dona Paula Viewpoint", "Leisure", "1", "50", "25", "08:00", "19:00", "Rocky promontory viewpoint where two rivers meet the sea."),
        ("Anjuna Flea Market", "Cultural", "2", "0", "0", "09:00", "18:00", "Open-air bazaar featuring local crafts, clothing, and souvenirs."),
        ("Mandovi River Cruise", "Leisure", "2", "450", "250", "17:00", "20:30", "Evening boat excursion featuring regional music and riverfront sights."),
    ],
    "DST004": [
        ("Government Botanical Garden", "Nature", "2", "100", "50", "07:00", "18:30", "Terraced garden featuring exotic flora, lawns, and fossil tree exhibits."),
        ("Ooty Lake", "Leisure", "2", "80", "40", "09:00", "18:00", "Artificial hill lake with pedal boating and shaded walkways."),
        ("Doddabetta Peak", "Nature", "2", "40", "20", "08:00", "18:00", "Highest Nilgiri peak with telescope house and mountain panoramas."),
        ("Rose Garden Ooty", "Nature", "1.5", "60", "30", "08:30", "18:00", "Colorful hillside garden hosting thousands of rose varieties."),
        ("Pykara Lake & Falls", "Nature", "2.5", "70", "35", "08:30", "17:30", "Scenic waterfall and lake surrounded by pine forests."),
        ("Tea Factory & Museum Ooty", "Cultural", "1.5", "100", "50", "09:00", "18:00", "Educational factory tour showcasing Nilgiri tea production."),
        ("Emerald Lake", "Nature", "2", "0", "0", "07:00", "17:30", "Quiet lake encircled by rolling tea plantations and hills."),
        ("St. Stephen Church", "Heritage", "1", "0", "0", "10:00", "17:00", "Historic wooden-beam hill church known for quiet surroundings."),
    ],
    "DST005": [
        ("Amber Fort", "Heritage", "3", "150", "75", "08:00", "17:30", "Hilltop Rajput fort featuring courtyards, mirror halls, and ramparts."),
        ("Hawa Mahal", "Heritage", "1", "50", "25", "09:00", "17:00", "Iconic five-story sandstone facade with latticed jharokha windows."),
        ("City Palace Jaipur", "Heritage", "2.5", "300", "150", "09:30", "17:00", "Royal palace complex with museums, courtyards, and textiles."),
        ("Jantar Mantar", "Heritage", "1.5", "100", "50", "09:00", "17:00", "Historic astronomical observatory housing stone sundials."),
        ("Nahargarh Fort", "Heritage", "2", "80", "40", "10:00", "17:30", "Aravalli hilltop fort offering panoramic views over Jaipur city."),
        ("Jal Mahal Viewpoint", "Leisure", "1", "0", "0", "06:00", "19:00", "Lakeside promenade overlooking the water palace pavilion."),
        ("Albert Hall Museum", "Cultural", "2", "100", "50", "09:00", "17:00", "State museum exhibiting pottery, armor, and regional art."),
        ("Johari Bazaar Walk", "Cultural", "2", "0", "0", "10:30", "20:00", "Traditional market street noted for textiles, crafts, and jewelry."),
    ],
    "DST006": [
        ("Hadimba Devi Temple", "Cultural", "1.5", "0", "0", "08:00", "18:00", "Historic cedar-forest temple featuring distinctive wooden architecture."),
        ("Solang Valley", "Nature", "3", "100", "50", "08:00", "17:00", "Alpine valley offering scenic ridge views and seasonal activities."),
        ("Mall Road Manali", "Leisure", "2", "0", "0", "09:00", "21:00", "Central town promenade lined with local crafts and cafés."),
        ("Vashisht Hot Springs", "Cultural", "1.5", "0", "0", "07:00", "20:00", "Hillside village known for natural thermal springs and stone temple."),
        ("Jogini Waterfall Trail", "Nature", "2.5", "0", "0", "07:00", "17:00", "Guided forest walking trail leading to a scenic mountain cascade."),
        ("Manu Temple", "Cultural", "1", "0", "0", "06:00", "18:00", "Quiet hillside shrine situated near old town lanes."),
        ("Van Vihar Park", "Leisure", "1.5", "30", "15", "08:00", "18:00", "Deodar-shaded riverfront park with walking paths and benches."),
        ("Atal Tunnel North Portal View", "Nature", "2.5", "0", "0", "08:00", "16:30", "High-altitude highway viewpoint showcasing dramatic mountain vistas."),
    ],
    "DST007": [
        ("Abbey Falls", "Nature", "1.5", "50", "25", "09:00", "17:00", "Coffee-estate waterfall accessed via a short shaded pathway."),
        ("Raja's Seat", "Leisure", "1.5", "40", "20", "06:00", "19:00", "Hilltop garden viewpoint popular for misty sunrise and sunset views."),
        ("Dubare Elephant Camp", "Wildlife", "2.5", "150", "75", "08:30", "16:00", "Riverside nature camp focused on wildlife observation and education."),
        ("Namdroling Monastery", "Cultural", "2", "0", "0", "09:00", "18:00", "Golden-roofed Tibetan monastery set amid peaceful gardens."),
        ("Talacauvery Viewpoint", "Cultural", "2", "0", "0", "06:30", "18:00", "Scenic hilltop shrine overlooking mist-covered valleys."),
        ("Mandalpatti Viewpoint", "Nature", "2.5", "80", "40", "07:00", "17:00", "High ridge viewpoint offering sweeping views of green hills."),
        ("Coffee Plantation Walk", "Nature", "2", "200", "100", "08:00", "17:00", "Guided estate walk introducing coffee and spice cultivation."),
        ("Madikeri Fort & Museum", "Heritage", "1.5", "30", "15", "10:00", "17:30", "Compact historic fort housing a small regional museum."),
    ],
    "DST008": [
        ("City Palace Udaipur", "Heritage", "3", "350", "175", "09:30", "17:30", "Lakeside royal complex featuring ornate balconies and museums."),
        ("Lake Pichola Boat Ride", "Leisure", "2", "450", "225", "09:00", "18:00", "Scenic lake cruise offering views of palaces and historic ghats."),
        ("Saheliyon-ki-Bari", "Nature", "1.5", "50", "25", "09:00", "19:00", "Historic courtyard garden with marble fountains and lotus pools."),
        ("Jagdish Temple", "Cultural", "1", "0", "0", "05:30", "20:00", "Carved stone temple situated near the old city palace entrance."),
        ("Fateh Sagar Lake", "Leisure", "2", "0", "0", "06:00", "20:00", "Artificial lake promenade surrounded by hills and small cafés."),
        ("Sajjangarh Monsoon Palace", "Heritage", "2", "150", "75", "09:00", "18:00", "Hilltop palace overlooking Udaipur lakes and Aravalli hills."),
        ("Bagore Ki Haveli", "Cultural", "1.5", "100", "50", "09:30", "17:30", "Restored waterfront mansion displaying folk costumes and art."),
        ("Ahar Cenotaphs", "Heritage", "1.5", "40", "20", "10:00", "17:00", "Historic marble memorial complex with quiet architectural walkways."),
    ],
    "DST009": [
        ("Tiger Hill Sunrise Point", "Nature", "2", "60", "30", "04:00", "09:00", "Famous early-morning ridge viewpoint overlooking Himalayan peaks."),
        ("Batasia Loop", "Heritage", "1", "50", "25", "06:00", "18:00", "Scenic spiral railway track and landscaped memorial garden."),
        ("Happy Valley Tea Estate", "Cultural", "2", "150", "75", "08:00", "16:30", "High-elevation tea garden offering guided leaf-processing walks."),
        ("Padmaja Naidu Zoological Park", "Wildlife", "2.5", "120", "60", "08:30", "16:30", "High-altitude conservation park featuring Himalayan wildlife."),
        ("Peace Pagoda Darjeeling", "Cultural", "1", "0", "0", "05:00", "19:00", "Serene hillside monument offering panoramic valley views."),
        ("Himalayan Mountaineering Institute", "Cultural", "1.5", "100", "50", "09:00", "17:00", "Museum documenting regional mountaineering history and equipment."),
        ("Darjeeling Ropeway View", "Leisure", "1.5", "260", "130", "10:00", "16:00", "Cable-car ride overlooking lush terraced tea slopes."),
        ("Chowrasta Mall Promenade", "Leisure", "1.5", "0", "0", "07:00", "20:00", "Historic town square surrounded by shops and mountain views."),
    ],
    "DST010": [
        ("Kodaikanal Lake", "Leisure", "2", "60", "30", "07:00", "18:00", "Star-shaped hill lake offering walking paths and boating."),
        ("Coaker's Walk", "Nature", "1", "30", "15", "07:00", "19:00", "Scenic cliffside walkway overlooking valleys and morning mist."),
        ("Bryant Park", "Nature", "1.5", "50", "25", "09:00", "18:00", "Botanical park noted for colorful flower beds and glasshouse."),
        ("Pillar Rocks", "Nature", "1.5", "30", "15", "09:00", "16:00", "Dramatic trio of granite rock pillars overlooking wooded cliffs."),
        ("Silver Cascade Falls", "Nature", "1", "0", "0", "06:00", "18:00", "Roadside mountain waterfall surrounded by cool forest air."),
        ("Pine Forest Walk", "Nature", "1.5", "20", "10", "08:00", "17:30", "Shaded hillside grove popular for photography and short walks."),
        ("Guna Caves Viewpoint", "Nature", "1.5", "40", "20", "08:30", "16:30", "Viewing area overlooking gnarled tree roots and deep ravines."),
        ("Kurinji Andavar Temple", "Cultural", "1", "0", "0", "07:00", "19:00", "Hilltop shrine offering distant views across mountain valleys."),
    ],
}

HOTEL_PREFIXES = [
    "Green Valley", "Mountain View", "Coastal Breeze", "Silver Mist",
    "Royal Orchid", "Palm Grove", "Horizon Crest", "Serene Retreat",
    "Heritage Courtyard", "Emerald Heights",
]
HOTEL_SUFFIXES = ["Demo Hotel", "Demo Resort", "Demo Suites", "Demo Inn", "Demo Lodge"]
HOTEL_CATEGORIES = ["3-Star", "4-Star", "5-Star"]
ROOM_TYPES = ["Standard", "Deluxe", "Family", "Suite"]
MEAL_PLANS = ["Room Only", "Breakfast", "Breakfast & Dinner"]
VEHICLE_SPECS = [
    ("Sedan", 4, (2200, 3200), 100, (12, 15), 300),
    ("SUV", 6, (3200, 4500), 100, (15, 18), 400),
    ("Tempo Traveller", 12, (5200, 7200), 150, (20, 25), 500),
]
SPECIAL_REQUIREMENTS_POOL = [
    "Breakfast included",
    "Early check-in if available",
    "Family-friendly activities",
    "AC transport required",
    "Window-view rooms preferred",
    "Relaxed sightseeing pace",
    "Vegetarian meal preference",
    "Ground-floor room preferred",
]


def _write_csv(path: Path, headers: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts).strip()
    return str(content).strip()


def _validate_enquiry(text: str, record: dict[str, str], dest_name: str) -> bool:
    """Verify LLM-generated enquiry preserves mandatory structured attributes."""
    if not text or len(text) < 25:
        return False
    low = text.lower()
    if dest_name.lower() not in low:
        return False
    if record["adults"] not in text:
        return False
    if record["budget"] not in text.replace(",", ""):
        return False
    # Check start date or end date presence (ISO or month/day text)
    if record["start_date"] not in text:
        return False
    if record["end_date"] not in text:
        return False
    # Reject accidental secrets/emails/phone numbers
    if "@" in text or re.search(r"\b\d{10}\b", text):
        return False
    return True


def _template_enquiry(record: dict[str, str], dest_name: str) -> str:
    kids_part = (
        f" and {record['children']} children"
        if int(record["children"]) > 0
        else ""
    )
    return (
        f"We are {record['adults']} adults{kids_part} planning a {record['duration_days']}-day "
        f"({record['nights']}-night) trip to {dest_name} from {record['start_date']} to "
        f"{record['end_date']}. We prefer a {record['hotel_category']} hotel, a private "
        f"{record['transport_preference']}, and {record['special_requirements'].lower()} "
        f"within a total budget of INR {record['budget']}."
    )


def generate_all_datasets(
    data_dir: Path = DATA_DIR,
    seed: int = 42,
    llm_limit: int = 10,
) -> dict[str, Any]:
    """Generate all 8 interconnected synthetic CSV datasets."""
    load_dotenv()
    fake = Faker("en_IN")
    Faker.seed(seed)
    random.seed(seed)

    # 1. Destinations (10)
    destinations = [dict(d) for d in DESTINATIONS]
    dest_by_id = {d["destination_id"]: d for d in destinations}

    # 2. Pricing Rules (5)
    pricing_rules: list[dict[str, str]] = [
        {
            "rule_id": "PR001",
            "client_id": "CL001",
            "markup_type": "Percentage",
            "markup_value": "10",
            "gst_percentage": "5",
            "gst_base": "Subtotal + Markup",
            "currency": "INR",
            "rounding_precision": "2",
            "effective_from": "2027-01-01",
            "effective_to": "2027-12-31",
            "is_active": "True",
        },
        {
            "rule_id": "PR002",
            "client_id": "CL002",
            "markup_type": "Percentage",
            "markup_value": "12",
            "gst_percentage": "5",
            "gst_base": "Subtotal + Markup",
            "currency": "INR",
            "rounding_precision": "2",
            "effective_from": "2027-01-01",
            "effective_to": "2027-12-31",
            "is_active": "True",
        },
        {
            "rule_id": "PR003",
            "client_id": "CL003",
            "markup_type": "Fixed",
            "markup_value": "2000",
            "gst_percentage": "5",
            "gst_base": "Subtotal + Markup",
            "currency": "INR",
            "rounding_precision": "2",
            "effective_from": "2027-01-01",
            "effective_to": "2027-12-31",
            "is_active": "True",
        },
        {
            "rule_id": "PR004",
            "client_id": "CL004",
            "markup_type": "Percentage",
            "markup_value": "8",
            "gst_percentage": "5",
            "gst_base": "Subtotal + Markup",
            "currency": "INR",
            "rounding_precision": "2",
            "effective_from": "2027-01-01",
            "effective_to": "2027-12-31",
            "is_active": "True",
        },
        {
            "rule_id": "PR005",
            "client_id": "CL005",
            "markup_type": "Fixed",
            "markup_value": "1500",
            "gst_percentage": "5",
            "gst_base": "Subtotal",
            "currency": "INR",
            "rounding_precision": "2",
            "effective_from": "2027-01-01",
            "effective_to": "2027-12-31",
            "is_active": "True",
        },
    ]

    # 3. Hotel Rates (100 = 10 per destination)
    hotel_rates: list[dict[str, str]] = []
    hr_idx = 1
    for d_idx, dest in enumerate(destinations):
        dest_id = dest["destination_id"]
        for h_slot in range(10):
            hotel_rate_id = f"HR{hr_idx:03d}"
            hotel_id = f"HTL{hr_idx:03d}"
            if hr_idx == 1:
                hotel_name = "Green Valley Demo Hotel"
                category = "3-Star"
                room_type = "Deluxe"
                max_occ = 2
                rate = 2500
                meal_plan = "Breakfast"
            elif hr_idx == 2:
                hotel_name = "Mountain View Demo Resort"
                category = "4-Star"
                room_type = "Deluxe"
                max_occ = 2
                rate = 4200
                meal_plan = "Breakfast"
            else:
                hotel_name = f"{HOTEL_PREFIXES[(d_idx + h_slot) % len(HOTEL_PREFIXES)]} {HOTEL_SUFFIXES[h_slot % len(HOTEL_SUFFIXES)]}"
                category = HOTEL_CATEGORIES[h_slot % len(HOTEL_CATEGORIES)]
                room_type = ROOM_TYPES[h_slot % len(ROOM_TYPES)]
                max_occ = 4 if room_type == "Family" else (3 if room_type == "Suite" else 2)
                base_ranges = {"3-Star": (2200, 3800), "4-Star": (3800, 6200), "5-Star": (6500, 11000)}
                lo, hi = base_ranges[category]
                rate = random.randrange(lo, hi + 1, 100)
                meal_plan = random.choice(MEAL_PLANS)

            hotel_rates.append(
                {
                    "hotel_rate_id": hotel_rate_id,
                    "hotel_id": hotel_id,
                    "hotel_name": hotel_name,
                    "destination_id": dest_id,
                    "hotel_category": category,
                    "room_type": room_type,
                    "max_occupancy": str(max_occ),
                    "rate_per_night": str(rate),
                    "meal_plan": meal_plan,
                    "valid_from": "2027-01-01",
                    "valid_to": "2027-12-31",
                    "currency": "INR",
                    "rate_source": "Synthetic Catalog",
                    "is_active": "True",
                }
            )
            hr_idx += 1

    # 4. Transport Rates (60 = 6 per destination)
    transport_rates: list[dict[str, str]] = []
    tr_idx = 1
    for dest in destinations:
        dest_id = dest["destination_id"]
        for v_slot in range(6):
            transport_rate_id = f"TR{tr_idx:03d}"
            vehicle_id = f"VEH{tr_idx:03d}"
            if tr_idx == 1:
                v_type, cap, rate_day, inc_km, extra_km, drv = ("Sedan", 4, 2500, 100, 12, 300)
                ac = "True"
            elif tr_idx == 2:
                v_type, cap, rate_day, inc_km, extra_km, drv = ("SUV", 6, 3500, 100, 15, 400)
                ac = "True"
            else:
                v_type, cap, rate_range, inc_km, extra_range, drv = VEHICLE_SPECS[v_slot % len(VEHICLE_SPECS)]
                rate_day = random.randrange(rate_range[0], rate_range[1] + 1, 100)
                extra_km = random.randint(extra_range[0], extra_range[1])
                ac = "True" if v_slot != 5 else "False"

            transport_rates.append(
                {
                    "transport_rate_id": transport_rate_id,
                    "vehicle_id": vehicle_id,
                    "destination_id": dest_id,
                    "vehicle_type": v_type,
                    "seating_capacity": str(cap),
                    "rate_type": "Per Day",
                    "rate_per_day": str(rate_day),
                    "rate_per_km": "",
                    "included_km_per_day": str(inc_km),
                    "extra_km_rate": str(extra_km),
                    "driver_allowance": str(drv),
                    "ac_available": ac,
                    "valid_from": "2027-01-01",
                    "valid_to": "2027-12-31",
                    "currency": "INR",
                    "rate_source": "Synthetic Catalog",
                    "is_active": "True",
                }
            )
            tr_idx += 1

    # 5. Sightseeing (80 = 8 per destination)
    sightseeing: list[dict[str, str]] = []
    att_idx = 1
    for dest in destinations:
        dest_id = dest["destination_id"]
        for name, a_type, dur, adult_fee, child_fee, open_t, close_t, desc in ATTRACTION_CATALOG[dest_id]:
            sightseeing.append(
                {
                    "attraction_id": f"ATT{att_idx:03d}",
                    "destination_id": dest_id,
                    "attraction_name": name,
                    "attraction_type": a_type,
                    "visit_duration_hours": dur,
                    "entry_fee_adult": adult_fee,
                    "entry_fee_child": child_fee,
                    "opening_time": open_t,
                    "closing_time": close_t,
                    "description": desc,
                    "is_active": "True",
                }
            )
            att_idx += 1

    # 6. Trip Requests (100) — Faker en_IN names, LLM-assisted natural language enquiries
    trip_requests: list[dict[str, str]] = []
    for i in range(1, 101):
        req_id = f"REQ{i:03d}"
        cust_id = f"CUST{i:03d}"
        cust_name = fake.name()
        if i == 1:
            dest_id = "DST001"
            start = date(2027, 1, 10)
            duration_days = 5
            adults = 4
            children = 0
            budget = 60000
            hotel_cat = "3-Star"
            transport_pref = "SUV"
            special = "Breakfast included"
            status = "Quoted"
        else:
            dest_id = destinations[(i - 1) % len(destinations)]["destination_id"]
            start = date(2027, 1, 5) + timedelta(days=random.randint(0, 320))
            duration_days = 5 if i <= 50 else random.choice([3, 4, 5, 6])
            adults = random.randint(2, 6)
            children = random.choice([0, 0, 1, 2])
            est_budget = (adults + children) * duration_days * random.randrange(2500, 5500, 500)
            budget = max(25000, min(200000, est_budget))
            hotel_cat = random.choice(HOTEL_CATEGORIES)
            transport_pref = "Tempo Traveller" if (adults + children) > 6 else random.choice(["Sedan", "SUV"])
            special = random.choice(SPECIAL_REQUIREMENTS_POOL)
            status = "Quoted" if i <= 50 else random.choice(["Pending", "Parsed", "Needs Clarification"])

        nights = duration_days - 1
        end = start + timedelta(days=nights)
        created_at = f"{(start - timedelta(days=random.randint(10, 45))).isoformat()}T{random.randint(9,19):02d}:{random.randint(0,59):02d}:00"

        trip_requests.append(
            {
                "request_id": req_id,
                "customer_id": cust_id,
                "customer_name": cust_name,
                "raw_request": "",  # populated below by LLM or template fallback
                "destination_id": dest_id,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "duration_days": str(duration_days),
                "nights": str(nights),
                "adults": str(adults),
                "children": str(children),
                "budget": str(budget),
                "hotel_category": hotel_cat,
                "transport_preference": transport_pref,
                "special_requirements": special,
                "request_status": status,
                "created_at": created_at,
            }
        )

    # Invoke live LLM (if configured and llm_limit > 0) ONLY for raw_request text
    llm_mode = get_llm_mode()
    llm_model_id = os.getenv("LLM_MODEL", "").strip() or "OfflineLLM"
    llm_attempted = 0
    llm_succeeded = 0
    llm_failed = 0
    template_fallback_count = 0
    llm_instance = None

    if llm_limit > 0 and llm_mode == "live":
        try:
            llm_instance = get_llm()
        except Exception as exc:
            print(f"[warn] Could not initialize LLM ({exc}); falling back to templates.")
            llm_instance = None

    for idx, req in enumerate(trip_requests):
        dest = dest_by_id[req["destination_id"]]
        if llm_instance is not None and idx < llm_limit:
            llm_attempted += 1
            prompt_text = ENQUIRY_USER_PROMPT_TEMPLATE.format(
                destination_name=dest["destination_name"],
                state=dest["state"],
                start_date=req["start_date"],
                end_date=req["end_date"],
                duration_days=req["duration_days"],
                nights=req["nights"],
                adults=req["adults"],
                children=req["children"],
                budget=req["budget"],
                hotel_category=req["hotel_category"],
                transport_preference=req["transport_preference"],
                special_requirements=req["special_requirements"],
            )
            try:
                response = llm_instance.invoke(
                    [
                        SystemMessage(content=ENQUIRY_SYSTEM_PROMPT),
                        HumanMessage(content=prompt_text),
                    ]
                )
                generated = _extract_text(response.content)
                if _validate_enquiry(generated, req, dest["destination_name"]):
                    req["raw_request"] = generated
                    llm_succeeded += 1
                    continue
                else:
                    llm_failed += 1
            except Exception as exc:
                print(f"[warn] LLM request failed for {req['request_id']}: {type(exc).__name__}")
                llm_failed += 1
        req["raw_request"] = _template_enquiry(req, dest["destination_name"])
        template_fallback_count += 1

    # Write parent CSVs first so calc_package_price_data can read authoritative records
    _write_csv(data_dir / "destinations.csv", list(APPROVED_DATASETS["destinations"]["required_columns"]), destinations)
    _write_csv(data_dir / "pricing_rules.csv", list(APPROVED_DATASETS["pricing_rules"]["required_columns"]), pricing_rules)
    _write_csv(data_dir / "hotel_rates.csv", list(APPROVED_DATASETS["hotel_rates"]["required_columns"]), hotel_rates)
    _write_csv(data_dir / "transport_rates.csv", list(APPROVED_DATASETS["transport_rates"]["required_columns"]), transport_rates)
    _write_csv(data_dir / "sightseeing.csv", list(APPROVED_DATASETS["sightseeing"]["required_columns"]), sightseeing)
    _write_csv(data_dir / "trip_requests.csv", list(APPROVED_DATASETS["trip_requests"]["required_columns"]), trip_requests)

    # Index rates by destination for clean foreign-key selection
    hotels_by_dest: dict[str, list[dict[str, str]]] = {}
    for h in hotel_rates:
        hotels_by_dest.setdefault(h["destination_id"], []).append(h)

    transports_by_dest: dict[str, list[dict[str, str]]] = {}
    for t in transport_rates:
        transports_by_dest.setdefault(t["destination_id"], []).append(t)

    atts_by_dest: dict[str, list[dict[str, str]]] = {}
    for a in sightseeing:
        atts_by_dest.setdefault(a["destination_id"], []).append(a)

    # 7. Quotations (50) — EVERY price computed deterministically via calc_package_price_data
    quotations: list[dict[str, str]] = []
    itinerary: list[dict[str, str]] = []
    it_idx = 1

    for q_idx in range(1, 51):
        req = trip_requests[q_idx - 1]
        dest_id = req["destination_id"]
        adults = int(req["adults"])
        children = int(req["children"])
        total_travellers = adults + children
        duration_days = int(req["duration_days"])
        nights = int(req["nights"])
        start_d = date.fromisoformat(req["start_date"])

        if q_idx == 1:
            hotel = hotels_by_dest["DST001"][0]       # HR001
            transport = transports_by_dest["DST001"][1]  # TR002
            rule = pricing_rules[0]                    # PR001
            selected_atts = atts_by_dest["DST001"][:2] # ATT001, ATT002
        else:
            dest_hotels = hotels_by_dest[dest_id]
            matching_hotels = [h for h in dest_hotels if h["hotel_category"] == req["hotel_category"]]
            hotel = random.choice(matching_hotels or dest_hotels)

            dest_transports = transports_by_dest[dest_id]
            capable_transports = [t for t in dest_transports if int(t["seating_capacity"]) >= total_travellers]
            preferred_transports = [t for t in capable_transports if t["vehicle_type"] == req["transport_preference"]]
            transport = random.choice(preferred_transports or capable_transports or dest_transports)

            rule = pricing_rules[(q_idx - 1) % len(pricing_rules)]
            selected_atts = random.sample(atts_by_dest[dest_id], k=min(3, len(atts_by_dest[dest_id])))

        rooms = math.ceil(total_travellers / int(hotel["max_occupancy"]))
        att_ids = [a["attraction_id"] for a in selected_atts]

        calc = calc_package_price_data(
            hotel_rate_id=hotel["hotel_rate_id"],
            transport_rate_id=transport["transport_rate_id"],
            rule_id=rule["rule_id"],
            rooms=rooms,
            nights=nights,
            transport_days=duration_days,
            adults=adults,
            children=children,
            attraction_ids=att_ids,
            additional_cost=Decimal("0"),
            travel_date=req["start_date"],
            currency="INR",
            data_dir=data_dir,
        )
        if calc["status"] != "ok":
            raise RuntimeError(f"Deterministic pricing failed for QTE{q_idx:03d}: {calc['error']}")

        quote_id = f"QTE{q_idx:03d}"
        created_at = f"{start_d.isoformat()}T10:00:00"
        if q_idx == 1:
            quote_status = "Draft"
            approved_by = approved_at = approved_ver = pdf_path = sent_at = ""
        else:
            quote_status = random.choice(["Draft", "Pending Approval", "Approved", "Sent", "Rejected"])
            if quote_status == "Approved":
                approved_by = "agent_manager"
                approved_at = f"{(start_d - timedelta(days=5)).isoformat()}T15:30:00"
                approved_ver = "1"
                pdf_path = f"outputs/{quote_id}_v1.pdf"
                sent_at = ""
            elif quote_status == "Sent":
                approved_by = "agent_manager"
                approved_at = f"{(start_d - timedelta(days=5)).isoformat()}T15:30:00"
                approved_ver = "1"
                pdf_path = f"outputs/{quote_id}_v1.pdf"
                sent_at = f"{(start_d - timedelta(days=4)).isoformat()}T11:00:00"
            else:
                approved_by = approved_at = approved_ver = pdf_path = sent_at = ""

        quotations.append(
            {
                "quote_id": quote_id,
                "request_id": req["request_id"],
                "hotel_rate_id": hotel["hotel_rate_id"],
                "transport_rate_id": transport["transport_rate_id"],
                "rule_id": rule["rule_id"],
                "room_count": str(rooms),
                "hotel_cost": calc["hotel_cost"],
                "transport_cost": calc["transport_cost"],
                "sightseeing_cost": calc["sightseeing_cost"],
                "additional_cost": calc["additional_cost"],
                "subtotal": calc["subtotal"],
                "markup_amount": calc["markup_amount"],
                "gst_amount": calc["gst_amount"],
                "total_price": calc["total_price"],
                "currency": "INR",
                "quote_version": "1",
                "quote_status": quote_status,
                "approved_by": approved_by,
                "approved_at": approved_at,
                "approved_version": approved_ver,
                "pdf_path": pdf_path,
                "sent_at": sent_at,
                "created_at": created_at,
            }
        )

        # 8. Itinerary (5 days × 50 quotes = exactly 250 records)
        for day_num in range(1, duration_days + 1):
            t_date = (start_d + timedelta(days=day_num - 1)).isoformat()
            if day_num == 1:
                att_id = ""
                act_name = f"Arrival in {dest_by_id[dest_id]['destination_name']} and hotel check-in"
                s_time, e_time = "12:00", "16:00"
                notes = f"Check-in at {hotel['hotel_name']} ({hotel['room_type']}, {hotel['meal_plan']})."
            elif day_num == duration_days:
                att_id = ""
                act_name = "Hotel checkout and departure"
                s_time, e_time = "09:00", "12:00"
                notes = f"Private {transport['vehicle_type']} drop to departure point."
            else:
                att_slot = day_num - 2
                if att_slot < len(selected_atts):
                    att = selected_atts[att_slot]
                    att_id = att["attraction_id"]
                    act_name = f"{att['attraction_name']} visit"
                    s_time, e_time = "10:00", "13:00"
                    notes = f"Synthetic itinerary activity ({att['attraction_type']}). Entry fees are synthetic test values."
                else:
                    att_id = ""
                    act_name = "Leisure and local exploration"
                    s_time, e_time = "10:30", "16:00"
                    notes = "Flexible day for local markets, cafés, and relaxation."

            itinerary.append(
                {
                    "itinerary_id": f"IT{it_idx:03d}",
                    "quote_id": quote_id,
                    "day_number": str(day_num),
                    "travel_date": t_date,
                    "destination_id": dest_id,
                    "attraction_id": att_id,
                    "activity_sequence": "1",
                    "activity_name": act_name,
                    "start_time": s_time,
                    "end_time": e_time,
                    "transport_required": "True",
                    "notes": notes,
                }
            )
            it_idx += 1

    _write_csv(data_dir / "quotations.csv", list(APPROVED_DATASETS["quotations"]["required_columns"]), quotations)
    _write_csv(data_dir / "itinerary.csv", list(APPROVED_DATASETS["itinerary"]["required_columns"]), itinerary)

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "faker_version": importlib.metadata.version("faker"),
        "faker_locale": "en_IN",
        "random_seed": seed,
        "llm_mode": llm_mode,
        "llm_provider": llm_model_id.split(":", 1)[0] if ":" in llm_model_id else "offline",
        "llm_model": llm_model_id,
        "llm_temperature_configured": 0,
        "llm_limit": llm_limit,
        "llm_attempted": llm_attempted,
        "llm_succeeded": llm_succeeded,
        "llm_failed": llm_failed,
        "template_fallback_count": template_fallback_count,
        "record_counts": {
            "destinations": len(destinations),
            "trip_requests": len(trip_requests),
            "hotel_rates": len(hotel_rates),
            "transport_rates": len(transport_rates),
            "sightseeing": len(sightseeing),
            "pricing_rules": len(pricing_rules),
            "quotations": len(quotations),
            "itinerary": len(itinerary),
        },
        "total_records": sum(
            [
                len(destinations),
                len(trip_requests),
                len(hotel_rates),
                len(transport_rates),
                len(sightseeing),
                len(pricing_rules),
                len(quotations),
                len(itinerary),
            ]
        ),
        "prompts": {
            "system_prompt": ENQUIRY_SYSTEM_PROMPT,
            "user_prompt_template": ENQUIRY_USER_PROMPT_TEMPLATE,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic CSV datasets for SVC-11.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Faker and random.")
    parser.add_argument(
        "--llm-limit",
        type=int,
        default=10,
        help="Maximum number of trip_requests.raw_request records to generate with the live LLM (0 = template only).",
    )
    args = parser.parse_args()
    meta = generate_all_datasets(seed=args.seed, llm_limit=args.llm_limit)
    print(json.dumps({k: v for k, v in meta.items() if k != "prompts"}, indent=2))
