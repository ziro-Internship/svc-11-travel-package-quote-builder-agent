"""Your agent's tools (Days 6-7). Add each new tool to TOOLS."""
from app.tools.calendar_tool import create_calendar_event
from app.tools.database_lookup import database_lookup
from app.tools.document_search import search_travel_documents
from app.tools.example_tool import lookup_record
from app.tools.hotel_search import search_hotel_rates
from app.tools.messaging import send_message
from app.tools.payment import create_payment_link, get_payment_status
from app.tools.pdf_generator import generate_quote_pdf
from app.tools.price_calculator import calc_package_price
from app.tools.sightseeing import get_sightseeing_info
from app.tools.transport_search import search_transport_rates

TOOLS = [
    lookup_record,
    send_message,
    database_lookup,
    search_hotel_rates,
    search_transport_rates,
    get_sightseeing_info,
    search_travel_documents,
    calc_package_price,
    generate_quote_pdf,
    create_payment_link,
    get_payment_status,
    create_calendar_event,
]

# Tools that change something in the real world need a human "yes" first (Day 11).
NEEDS_APPROVAL = {
    "send_message",
    "create_payment_link",
    "create_calendar_event",
}
