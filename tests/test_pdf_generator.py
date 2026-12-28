from pathlib import Path

from app.tools.pdf_generator import generate_quote_pdf_data


def _sample_quotation(quote_id: str = "QTE001", version: int = 1, status: str = "Draft") -> dict:
    return {
        "quote_id": quote_id,
        "quote_version": version,
        "quote_status": status,
        "request_id": "REQ001",
        "customer_name": "Customer A (Synthetic)",
        "destination": "Munnar",
        "start_date": "2027-01-10",
        "end_date": "2027-01-14",
        "adults": 4,
        "children": 0,
        "currency": "INR",
        "special_requirements": "Breakfast included, private AC SUV",
        "hotel": {
            "hotel_rate_id": "HR001",
            "hotel_name": "Green Valley Demo Hotel",
            "hotel_category": "3-Star",
            "room_type": "Deluxe",
            "rooms": 2,
            "nights": 4,
            "rate_source": "Synthetic Catalog",
        },
        "transport": {
            "transport_rate_id": "TR002",
            "vehicle_type": "SUV",
            "seating_capacity": 6,
            "rate_type": "Per Day",
            "days": 5,
            "ac_available": True,
            "rate_source": "Synthetic Catalog",
        },
        "itinerary": [
            {"day_number": 1, "travel_date": "2027-01-10", "activity_name": "Arrival and check-in", "notes": "Evening leisure"},
            {"day_number": 2, "travel_date": "2027-01-11", "activity_name": "Tea Museum visit", "notes": "Morning session"},
        ],
        "sightseeing": [
            {"attraction_id": "ATT001", "attraction_name": "Tea Museum", "entry_fee_adult": "150.00", "entry_fee_child": "75.00"},
            {"attraction_id": "ATT002", "attraction_name": "Mattupetty Dam", "entry_fee_adult": "50.00", "entry_fee_child": "25.00"},
        ],
        "pricing_breakdown": {
            "hotel_cost": "20000.00",
            "transport_cost": "19500.00",
            "sightseeing_cost": "800.00",
            "additional_cost": "0.00",
            "subtotal": "40300.00",
            "markup_type": "Percentage",
            "markup_value": "10",
            "markup_amount": "4030.00",
            "amount_before_gst": "44330.00",
            "gst_percentage": "5",
            "gst_base": "Subtotal + Markup",
            "gst_amount": "2216.50",
            "total_price": "46546.50",
            "currency": "INR",
        },
    }


def test_valid_pdf_generated_and_draft_marked(tmp_path: Path):
    result = generate_quote_pdf_data(
        _sample_quotation(status="Draft"),
        output_dir=tmp_path,
        allowed_root=tmp_path,
    )
    assert result["status"] == "ok"
    assert result["is_draft"] is True
    assert result["auto_sent"] is False
    pdf_path = Path(result["pdf_path"])
    assert pdf_path.is_file()
    header = pdf_path.read_bytes()[:5]
    assert header == b"%PDF-"
    assert result["file_size_bytes"] > 1000


def test_correct_filename_version_and_no_overwrite(tmp_path: Path):
    first = generate_quote_pdf_data(
        _sample_quotation(quote_id="QTE010", version=2, status="Approved"),
        output_dir=tmp_path,
        allowed_root=tmp_path,
    )
    assert first["status"] == "ok"
    assert first["filename"] == "QTE010_v2.pdf"
    assert first["is_draft"] is False

    # Attempt to overwrite same version must be blocked
    duplicate = generate_quote_pdf_data(
        _sample_quotation(quote_id="QTE010", version=2, status="Approved"),
        output_dir=tmp_path,
        allowed_root=tmp_path,
    )
    assert duplicate["status"] == "error"
    assert "overwrite" in duplicate["error"].lower()


def test_missing_required_information_rejected(tmp_path: Path):
    bad = _sample_quotation()
    del bad["pricing_breakdown"]
    result = generate_quote_pdf_data(bad, output_dir=tmp_path, allowed_root=tmp_path)
    assert result["status"] == "error"
    assert "pricing_breakdown" in result["error"]


def test_invalid_output_path_traversal_rejected(tmp_path: Path):
    traversal = generate_quote_pdf_data(
        _sample_quotation(),
        output_dir=tmp_path / ".." / "escape",
        allowed_root=tmp_path,
    )
    assert traversal["status"] == "error"
    assert "traversal" in traversal["error"].lower() or "escapes" in traversal["error"].lower()

    bad_id = generate_quote_pdf_data(
        _sample_quotation(quote_id="../evil"),
        output_dir=tmp_path,
        allowed_root=tmp_path,
    )
    assert bad_id["status"] == "error"


def test_multi_page_itinerary_handled(tmp_path: Path):
    quote = _sample_quotation(quote_id="QTE_MULTI", version=1)
    quote["itinerary"] = [
        {
            "day_number": i,
            "travel_date": "2027-01-10",
            "activity_name": f"Extended sightseeing activity {i} with detailed schedule description",
            "notes": f"Notes for day {i} including transfer timing and meal break details.",
        }
        for i in range(1, 45)
    ]
    result = generate_quote_pdf_data(quote, output_dir=tmp_path, allowed_root=tmp_path)
    assert result["status"] == "ok"
    pdf_bytes = Path(result["pdf_path"]).read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    # Multi-page PDFs contain multiple /Type /Page objects (excluding /Pages)
    assert pdf_bytes.count(b"/Type /Page\n") >= 2 or pdf_bytes.count(b"/Type /Page ") >= 2
