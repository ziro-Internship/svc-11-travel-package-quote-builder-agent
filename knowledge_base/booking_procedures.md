# Booking Procedures

- **Document ID:** KB-DOC-001
- **Version:** 1.0.0
- **Category:** Operations & Booking Policy

> **Synthetic Demonstration Disclaimer:** This document contains fictional demonstration policies created strictly for the SVC-11 Travel Package Quote Builder Agent internship project. It does not represent the actual policies of any real travel agency. All package rates, markup, GST, and final prices are computed exclusively from structured datasets using the deterministic `calc_package_price` calculator.

## Enquiry and Quotation Lifecycle

1. **Requirement Collection:** A customer shares destination, travel dates, number of adults and children, optional budget, hotel category preference, vehicle preference, and any special requirements.
2. **Clarification:** If mandatory details (destination, start date, end date, or adult traveller count) are missing, the agent requests clarification before searching rates or generating a quotation.
3. **Draft Quotation:** The agent retrieves active catalog records from the structured datasets and calculates pricing deterministically. Draft quotations are not yet approved for delivery.
4. **Human Review and Approval:** Every quotation must be reviewed and explicitly approved by an authorized human agent through trusted application controls before delivery.
5. **Delivery:** Only after trusted approval is verified for the exact quotation version may the approved PDF be delivered to the customer.

## Booking Confirmation Rules

- A quotation or itinerary draft is **not** a confirmed booking.
- Hotel rooms and transport vehicles are held only after formal customer acceptance, verified human approval, and completion of the agency's booking confirmation step.
- Any modification to travel dates, hotel category, traveller count, or itinerary creates a new quotation version and invalidates prior approval.

## Required Traveller Information

- Full names matching valid government-issued photo identification for all adult travellers (collected only through secure booking channels, never stored in demo RAG documents).
- Emergency contact details submitted prior to travel departure.
- Special accessibility, dietary, or child-seat requests notified at least 72 hours before departure.
