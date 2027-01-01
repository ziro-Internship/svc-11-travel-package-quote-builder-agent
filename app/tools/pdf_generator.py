"""Quotation PDF generator using ReportLab.

Produces professional, multi-page travel quotation PDFs with agency branding
from config/client.yaml, complete pricing breakdowns, INR formatting, draft
watermarks/banners for unapproved quotes, synthetic data disclaimers, and
strict path-traversal and overwrite protection.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml
from langchain_core.tools import tool
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.tools.database_lookup import parse_iso_date

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CLIENT_CONFIG = PROJECT_ROOT / "config" / "client.yaml"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

SYNTHETIC_DISCLAIMER = (
    "DISCLAIMER: All rates, attractions, itineraries, and pricing shown in this "
    "quotation are generated using synthetic test data for development and "
    "demonstration purposes. They do not represent confirmed real-world supplier "
    "rates or guaranteed availability."
)


def _load_client_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CLIENT_CONFIG
    if not path.is_file():
        return {
            "client_name": "Travel Agency",
            "city": "Hyderabad",
            "timezone": "Asia/Kolkata",
            "contact_hours": "09:00-21:00",
            "currency": "INR",
        }
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _format_inr(amount: Any, currency: str = "INR") -> str:
    """Format monetary values cleanly with INR text so fonts never drop the rupee glyph."""
    try:
        dec = Decimal(str(amount).strip())
        return f"{currency} {dec:,.2f}"
    except (InvalidOperation, ValueError):
        return f"{currency} {amount}"


def _resolve_safe_output_path(
    quote_id: str,
    quote_version: int,
    output_dir: Path | str | None = None,
    allowed_root: Path | str | None = None,
) -> Path:
    if not isinstance(quote_id, str) or not _SAFE_ID_RE.fullmatch(quote_id.strip()):
        raise ValueError(
            f"Invalid quote_id {quote_id!r}. Only alphanumeric characters, underscores, and hyphens are allowed."
        )
    if isinstance(quote_version, bool) or not isinstance(quote_version, int) or quote_version < 1:
        raise ValueError(f"quote_version must be an integer >= 1, got {quote_version!r}.")

    raw_dir = str(output_dir).strip() if output_dir is not None else ""
    if output_dir is not None and ("\x00" in raw_dir or ".." in Path(raw_dir).parts):
        raise ValueError(f"Invalid output_dir {output_dir!r}. Path traversal is not permitted.")

    base_dir = Path(output_dir).resolve() if output_dir is not None else DEFAULT_OUTPUT_DIR.resolve()
    if allowed_root is not None:
        root_resolved = Path(allowed_root).resolve()
        if not base_dir.is_relative_to(root_resolved):
            raise ValueError(
                f"Output directory '{base_dir}' escapes allowed directory '{root_resolved}'."
            )
    elif output_dir is not None:
        # When caller passes an explicit relative path, ensure it stays inside PROJECT_ROOT
        if not Path(output_dir).is_absolute() and not base_dir.is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError(f"Relative output directory '{output_dir}' escapes project root.")

    filename = f"{quote_id.strip()}_v{quote_version}.pdf"
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir):
        raise ValueError(f"Resolved PDF path '{target}' escapes output directory '{base_dir}'.")
    return target


def _validate_quotation(quotation: dict[str, Any]) -> None:
    if not isinstance(quotation, dict):
        raise ValueError("Quotation payload must be a dictionary.")

    required_fields = (
        "quote_id",
        "quote_version",
        "destination",
        "start_date",
        "end_date",
        "adults",
        "hotel",
        "transport",
        "pricing_breakdown",
    )
    missing = [field for field in required_fields if quotation.get(field) in (None, "", [])]
    if missing:
        raise ValueError(f"Missing required quotation field(s): {', '.join(missing)}.")

    start = parse_iso_date(str(quotation["start_date"]), "start_date")
    end = parse_iso_date(str(quotation["end_date"]), "end_date")
    if end < start:
        raise ValueError(f"end_date ({end.isoformat()}) cannot precede start_date ({start.isoformat()}).")

    adults = quotation["adults"]
    if isinstance(adults, bool) or not isinstance(adults, int) or adults < 1:
        raise ValueError("adults must be an integer >= 1.")

    children = quotation.get("children", 0)
    if isinstance(children, bool) or not isinstance(children, int) or children < 0:
        raise ValueError("children must be an integer >= 0.")

    pricing = quotation["pricing_breakdown"]
    if not isinstance(pricing, dict) or pricing.get("total_price") in (None, ""):
        raise ValueError("pricing_breakdown must include a valid 'total_price'.")

    if not isinstance(quotation["hotel"], dict):
        raise ValueError("hotel must be a dictionary.")
    if not isinstance(quotation["transport"], dict):
        raise ValueError("transport must be a dictionary.")


def _build_pdf_elements(
    quotation: dict[str, Any],
    client: dict[str, Any],
) -> list[Any]:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "QuoteTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1B365D"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "QuoteSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=8,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1B365D"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
    )
    draft_style = ParagraphStyle(
        "DraftBanner",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.white,
        alignment=1,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#6B7280"),
        leading=11,
    )

    quote_id = str(quotation["quote_id"]).strip()
    quote_version = int(quotation["quote_version"])
    status = str(quotation.get("quote_status", "Draft")).strip() or "Draft"
    is_approved = status.lower() in {"approved", "sent"}
    currency = str(quotation.get("currency") or quotation["pricing_breakdown"].get("currency") or client.get("currency", "INR")).upper()

    elements: list[Any] = []

    # Draft banner for unapproved quotations
    if not is_approved:
        banner = Table(
            [[Paragraph(f"<b>DRAFT QUOTATION - NOT APPROVED FOR DELIVERY ({status.upper()})</b>", draft_style)]],
            colWidths=[170 * mm],
        )
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#B45309")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(banner)
        elements.append(Spacer(1, 8))

    # Agency & quote header
    agency_name = client.get("client_name", "Travel Agency")
    agency_city = client.get("city", "")
    contact_hours = client.get("contact_hours", "")
    timezone = client.get("timezone", "Asia/Kolkata")
    elements.append(Paragraph(f"{agency_name} - Travel Quotation", title_style))
    meta_parts = [f"Location: {agency_city}" if agency_city else "", f"Hours: {contact_hours} ({timezone})" if contact_hours else ""]
    elements.append(Paragraph(" | ".join(p for p in meta_parts if p), subtitle_style))

    header_data = [
        ["Quotation ID", quote_id, "Version", f"v{quote_version}"],
        ["Status", status, "Currency", currency],
    ]
    header_table = Table(header_data, colWidths=[35 * mm, 50 * mm, 35 * mm, 50 * mm])
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EDF2F7")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EDF2F7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 8))

    # Customer & trip requirements
    elements.append(Paragraph("Customer &amp; Trip Requirements", section_style))
    customer_name = quotation.get("customer_name") or quotation.get("customer_id") or "Valued Customer"
    adults = int(quotation["adults"])
    children = int(quotation.get("children", 0))
    traveller_text = f"{adults} Adult(s)" + (f", {children} Child(ren)" if children else "")
    trip_rows = [
        ["Customer", str(customer_name), "Destination", str(quotation["destination"])],
        ["Travel Dates", f"{quotation['start_date']} to {quotation['end_date']}", "Travellers", traveller_text],
    ]
    if quotation.get("special_requirements"):
        trip_rows.append(["Preferences", str(quotation["special_requirements"]), "Request ID", str(quotation.get("request_id", "-"))])
    trip_table = Table(trip_rows, colWidths=[35 * mm, 50 * mm, 35 * mm, 50 * mm])
    trip_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EDF2F7")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EDF2F7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(trip_table)

    # Accommodation
    hotel = quotation["hotel"]
    elements.append(Paragraph("Selected Accommodation", section_style))
    hotel_rows = [
        ["Hotel", "Category", "Room Type", "Rooms", "Nights", "Rate ID / Source"],
        [
            Paragraph(str(hotel.get("hotel_name", "-")), body_style),
            str(hotel.get("hotel_category", "-")),
            str(hotel.get("room_type", "-")),
            str(hotel.get("rooms", quotation.get("rooms", "-"))),
            str(hotel.get("nights", quotation.get("nights", "-"))),
            Paragraph(f"{hotel.get('hotel_rate_id', '-')} ({hotel.get('rate_source', 'Catalog')})", body_style),
        ],
    ]
    hotel_table = Table(hotel_rows, colWidths=[45 * mm, 22 * mm, 24 * mm, 16 * mm, 16 * mm, 47 * mm])
    hotel_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(hotel_table)

    # Transportation
    transport = quotation["transport"]
    elements.append(Paragraph("Selected Transportation", section_style))
    transport_rows = [
        ["Vehicle Type", "Capacity", "Rate Type", "Days", "AC", "Rate ID / Source"],
        [
            str(transport.get("vehicle_type", "-")),
            str(transport.get("seating_capacity", "-")),
            str(transport.get("rate_type", "-")),
            str(transport.get("days", quotation.get("transport_days", "-"))),
            "Yes" if transport.get("ac_available", True) else "No",
            Paragraph(f"{transport.get('transport_rate_id', '-')} ({transport.get('rate_source', 'Catalog')})", body_style),
        ],
    ]
    transport_table = Table(transport_rows, colWidths=[38 * mm, 20 * mm, 25 * mm, 15 * mm, 15 * mm, 57 * mm])
    transport_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(transport_table)

    # Day-wise itinerary (supports multi-page with repeatRows=1)
    itinerary = quotation.get("itinerary") or []
    elements.append(Paragraph("Day-wise Itinerary", section_style))
    if itinerary:
        itin_rows = [["Day", "Date", "Activity", "Notes"]]
        for item in itinerary:
            itin_rows.append(
                [
                    str(item.get("day_number", "-")),
                    str(item.get("travel_date", "-")),
                    Paragraph(str(item.get("activity_name", "-")), body_style),
                    Paragraph(str(item.get("notes", "")), body_style),
                ]
            )
        itin_table = Table(itin_rows, colWidths=[15 * mm, 26 * mm, 75 * mm, 54 * mm], repeatRows=1)
        itin_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(itin_table)
    else:
        elements.append(Paragraph("Itinerary details will be attached upon confirmation.", body_style))

    # Sightseeing
    sightseeing = quotation.get("sightseeing") or []
    if sightseeing:
        elements.append(Paragraph("Sightseeing &amp; Attractions", section_style))
        ss_rows = [["Attraction ID", "Attraction Name", "Adult Fee", "Child Fee"]]
        for s in sightseeing:
            if isinstance(s, dict):
                ss_rows.append(
                    [
                        str(s.get("attraction_id", "-")),
                        Paragraph(str(s.get("attraction_name", "-")), body_style),
                        _format_inr(s.get("entry_fee_adult", "0"), currency),
                        _format_inr(s.get("entry_fee_child", "0"), currency) if s.get("entry_fee_child") is not None else "-",
                    ]
                )
            else:
                ss_rows.append(["-", Paragraph(str(s), body_style), "-", "-"])
        ss_table = Table(ss_rows, colWidths=[28 * mm, 82 * mm, 30 * mm, 30 * mm], repeatRows=1)
        ss_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(ss_table)

    # Pricing breakdown
    pricing = quotation["pricing_breakdown"]
    elements.append(Paragraph("Pricing Breakdown", section_style))
    price_rows = [
        ["Component", f"Amount ({currency})"],
        ["Accommodation Cost", _format_inr(pricing.get("hotel_cost", "0.00"), currency)],
        ["Transportation Cost", _format_inr(pricing.get("transport_cost", "0.00"), currency)],
        ["Sightseeing Cost", _format_inr(pricing.get("sightseeing_cost", "0.00"), currency)],
        ["Additional Expenses", _format_inr(pricing.get("additional_cost", "0.00"), currency)],
        ["Subtotal", _format_inr(pricing.get("subtotal", "0.00"), currency)],
        [f"Agency Markup ({pricing.get('markup_type', '')} {pricing.get('markup_value', '')})".strip(), _format_inr(pricing.get("markup_amount", "0.00"), currency)],
        [f"GST ({pricing.get('gst_percentage', '5')}% on {pricing.get('gst_base', 'Subtotal + Markup')})", _format_inr(pricing.get("gst_amount", "0.00"), currency)],
        ["Total Package Price", _format_inr(pricing.get("total_price", "0.00"), currency)],
    ]
    price_table = Table(price_rows, colWidths=[110 * mm, 60 * mm])
    price_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#EDF2F7")),
                ("FONTNAME", (0, 5), (-1, 5), "Helvetica-Bold"),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E6F4EA")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, -1), (-1, -1), 10),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(price_table)

    # Inclusions & exclusions
    inclusions = quotation.get("inclusions") or [
        "Hotel accommodation as specified above",
        "Private transportation as selected",
        "Listed sightseeing entry fees (synthetic)",
    ]
    exclusions = quotation.get("exclusions") or [
        "Airfare / train tickets",
        "Personal expenses, tips, and laundry",
        "Optional activities not listed in the itinerary",
    ]
    elements.append(Paragraph("Inclusions &amp; Exclusions", section_style))
    inc_text = "<br/>".join(f"- {item}" for item in inclusions)
    exc_text = "<br/>".join(f"- {item}" for item in exclusions)
    inc_exc_table = Table(
        [
            ["Inclusions", "Exclusions"],
            [Paragraph(inc_text, body_style), Paragraph(exc_text, body_style)],
        ],
        colWidths=[85 * mm, 85 * mm],
    )
    inc_exc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(inc_exc_table)
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(SYNTHETIC_DISCLAIMER, disclaimer_style))

    return elements


def generate_quote_pdf_data(
    quotation: dict[str, Any],
    output_dir: Path | str | None = None,
    allowed_root: Path | str | None = None,
    client_config_path: Path | str | None = None,
    client_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a quotation PDF on disk without sending it automatically."""
    try:
        _validate_quotation(quotation)
        quote_id = str(quotation["quote_id"]).strip()
        quote_version = int(quotation["quote_version"])
        target_path = _resolve_safe_output_path(
            quote_id=quote_id,
            quote_version=quote_version,
            output_dir=output_dir,
            allowed_root=allowed_root,
        )
    except ValueError as exc:
        return {
            "status": "error",
            "pdf_path": None,
            "quote_id": quotation.get("quote_id") if isinstance(quotation, dict) else None,
            "quote_version": quotation.get("quote_version") if isinstance(quotation, dict) else None,
            "error": str(exc),
            "message": str(exc),
        }

    if target_path.exists():
        msg = (
            f"Quotation PDF '{target_path.name}' already exists. "
            "Refusing to overwrite an existing quotation version; increment quote_version instead."
        )
        return {
            "status": "error",
            "pdf_path": str(target_path),
            "quote_id": quote_id,
            "quote_version": quote_version,
            "error": msg,
            "message": msg,
        }

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        client = client_config if client_config is not None else _load_client_config(client_config_path)
        elements = _build_pdf_elements(quotation, client)
        doc = SimpleDocTemplate(
            str(target_path),
            pagesize=A4,
            leftMargin=20 * mm,
            rightMargin=20 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title=f"Quotation {quote_id} v{quote_version}",
            author=str(client.get("client_name", "Travel Agency")),
        )
        doc.build(elements)
    except Exception as exc:
        # Clean up any partially written PDF so it is never treated as valid.
        try:
            if target_path.exists():
                target_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {
            "status": "error",
            "pdf_path": None,
            "quote_id": quote_id,
            "quote_version": quote_version,
            "error": f"PDF generation failed: {exc}",
            "message": f"PDF generation failed: {exc}",
        }

    status = str(quotation.get("quote_status", "Draft")).strip() or "Draft"
    return {
        "status": "ok",
        "quote_id": quote_id,
        "quote_version": quote_version,
        "quote_status": status,
        "is_draft": status.lower() not in {"approved", "sent"},
        "pdf_path": str(target_path),
        "filename": target_path.name,
        "file_size_bytes": target_path.stat().st_size,
        "auto_sent": False,
        "error": None,
        "message": f"Generated quotation PDF '{target_path.name}' ({'DRAFT' if status.lower() not in {'approved', 'sent'} else status}).",
    }


@tool
def generate_quote_pdf(
    quotation: dict[str, Any],
    output_dir: str | None = None,
) -> str:
    """Generate a professional travel quotation PDF locally using ReportLab.

    Requires structured quotation data including pricing_breakdown from
    calc_package_price. Unapproved quotes are clearly marked as DRAFT.
    Does not send the document automatically.
    """
    result = generate_quote_pdf_data(quotation=quotation, output_dir=output_dir)
    return json.dumps(result, ensure_ascii=False)
