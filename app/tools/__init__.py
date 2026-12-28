"""Your agent's tools (Days 6-7). Add each new tool to TOOLS."""
from app.tools.database_lookup import database_lookup
from app.tools.example_tool import lookup_record, send_message
from app.tools.hotel_search import search_hotel_rates
from app.tools.sightseeing import get_sightseeing_info
from app.tools.transport_search import search_transport_rates

TOOLS = [
    lookup_record,
    send_message,
    database_lookup,
    search_hotel_rates,
    search_transport_rates,
    get_sightseeing_info,
]

# Tools that change something in the real world need a human "yes" first (Day 11).
NEEDS_APPROVAL = {"send_message"}
