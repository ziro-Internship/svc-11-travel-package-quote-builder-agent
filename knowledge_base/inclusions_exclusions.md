# Package Inclusions and Exclusions

- **Document ID:** KB-DOC-005
- **Version:** 1.0.0
- **Category:** Quotation Terms

> **Synthetic Demonstration Disclaimer:** This document contains fictional demonstration policies created strictly for the SVC-11 Travel Package Quote Builder Agent internship project. It does not represent the actual policies of any real travel agency. Exact prices, taxes, and markups are calculated strictly by `calc_package_price` using structured datasets.

## Typical Demonstration Inclusions

- Hotel accommodation for the specified number of nights and rooms in the approved quotation.
- Private or designated ground transport matching the selected vehicle category for the agreed trip duration.
- Driver allowance when reflected in the authoritative transport rate record.
- Sightseeing itinerary planning grounded in active destination catalog attractions.
- Applicable agency markup and GST as calculated deterministically by `calc_package_price`.

## Typical Demonstration Exclusions

- Personal expenses such as laundry, telephone calls, tips, beverages, and room service.
- Meals other than those explicitly listed in the selected hotel meal plan.
- Airfare, train tickets, or interstate bus tickets unless separately quoted.
- Travel insurance, medical expenses, and emergency evacuation costs.
- Camera fees, boating add-ons, or optional adventure activities not listed in the quotation breakdown.
- Early check-in or late check-out charges outside standard hotel timings.

## Discrepancy Rule

- If any descriptive policy summary conflicts with a specific line item in an approved quotation or structured pricing rule, the deterministic calculator output and approved quotation PDF govern the price, and a human consultant reviews any term clarification.
