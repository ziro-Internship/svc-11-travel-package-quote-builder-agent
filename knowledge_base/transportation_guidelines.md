# Transportation Guidelines

- **Document ID:** KB-DOC-004
- **Version:** 1.0.0
- **Category:** Ground Transport Policy

> **Synthetic Demonstration Disclaimer:** This document contains fictional demonstration policies created strictly for the SVC-11 Travel Package Quote Builder Agent internship project. It does not represent the actual policies of any real travel agency. Transport rates, driver allowances, and capacity limits are NOT stored here; structured datasets (`transport_rates.csv`) and `calc_package_price` are the authoritative sources for pricing.

## Vehicle Selection and Capacity

- Vehicle type (such as Sedan, SUV, or Tempo Traveller) must match total traveller count (adults plus children) and expected luggage volume.
- The agent retrieves compatible vehicles with sufficient seating capacity from the structured transport catalog.
- AC and non-AC preferences are applied as catalog search filters where supported.

## Service Hours and Driver Policies

- Standard demonstration sightseeing duty hours are up to 10 hours per day within the agreed itinerary route.
- For hill-station destinations such as Munnar or Ooty, air conditioning may be switched off on steep uphill climbs for vehicle safety.
- Night driving restrictions may apply on certain forest or mountain routes under local regulations.

## Luggage and Pickup Coordination

- Customers with oversized luggage, strollers, or sports equipment should mention it during requirement collection so a larger vehicle can be selected.
- Exact pickup times, driver contact numbers, and vehicle registration details are shared by the human operations team closer to the departure date.
- Per-day and per-kilometre billing models are never mixed within the same quotation calculation.
