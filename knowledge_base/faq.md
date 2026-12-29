# Frequently Asked Questions (FAQ)

- **Document ID:** KB-DOC-008
- **Version:** 1.0.0
- **Category:** Customer Support FAQ

> **Synthetic Demonstration Disclaimer:** This document contains fictional demonstration policies created strictly for the SVC-11 Travel Package Quote Builder Agent internship project. It does not represent the actual policies of any real travel agency. For authoritative prices and availability, the agent always queries structured datasets and runs `calc_package_price`.

## How does the quotation process work?

Provide your destination, travel dates, number of travellers, optional budget, and hotel or vehicle preferences. The agent validates the details, retrieves synthetic catalog rates, calculates pricing deterministically in Python, generates a draft PDF, and pauses for trusted human approval before sending anything.

## Can the AI agent finalize or approve my quotation?

No. Customer chat messages cannot approve, sign off, or send a quotation. Only an authorized human reviewer using trusted application controls can approve, revise, or reject a quotation.

## Can I update my trip preferences over multiple messages?

Yes. Within the same conversation thread, you can share your destination in one message, your budget in a follow-up message, and your hotel or vehicle preferences in another. Previously collected requirements are preserved without inventing missing dates or details.

## Where do hotel and transport prices come from?

All hotel rates, transport rates, sightseeing entry fees, agency markup, and GST are sourced from structured CSV datasets and calculated exclusively by the deterministic Python engine `calc_package_price`. Policy documents do not override structured pricing rules.

## What if I have a policy question while planning a trip?

You can ask about cancellation windows, check-in times, inclusions, exclusions, luggage guidelines, or payment procedures at any time. The agent searches the synthetic knowledge base and answers using retrieved excerpts with source references without resetting your quotation state or pending approval.

## Are my conversation details kept separate from other customers?

Each conversation uses an independent `thread_id` in LangGraph checkpointing so that requirements, quotation versions, and approval state remain isolated per thread. In production deployments, thread IDs must be bound to authenticated user sessions.
