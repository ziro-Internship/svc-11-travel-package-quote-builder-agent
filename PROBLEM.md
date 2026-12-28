# SVC-11 · Travel Package Quote Builder Agent

## Problem Definition

### Overview

Travel agencies receive numerous customer enquiries for customized travel packages through WhatsApp, phone calls, emails, and direct conversations.

Each customer has different requirements regarding destinations, travel dates, budget, accommodation, transportation, sightseeing, and the number of travellers.

Travel agents currently spend significant time collecting these requirements, searching for hotel and transportation rates, preparing day-wise itineraries, calculating package prices, and creating quotation documents manually.

This repetitive process increases operational workload, creates opportunities for pricing errors, and delays customer responses.

The Travel Package Quote Builder Agent aims to simplify this process through AI-powered itinerary planning, structured rate retrieval, deterministic pricing calculations, professional PDF generation, and human approval.

---

## Who Uses It

### Primary Users

| User | Role | Requirement |
|---|---|---|
| Travel Agent | Handles customer enquiries and prepares quotations | Generate accurate travel quotations quickly |
| Travel Agency Owner | Manages business operations and profitability | Improve operational efficiency and pricing consistency |
| Tour Operator | Organizes customized travel packages | Create structured itineraries with accommodation and transportation |
| Travel Consultant | Recommends suitable travel options | Provide personalized packages based on customer preferences |

### Secondary Users

- **Customers:** Receive personalized travel itineraries and transparent package quotations.
- **Operations Staff:** Coordinate hotel arrangements, transportation, and sightseeing activities.
- **Sales Teams:** Follow up on customer enquiries and convert quotations into bookings.

---

## Current Business Workflow

The existing manual travel quotation process typically follows these steps:

```text
       Customer Enquiry
              |
              v
    Collect Trip Requirements
              |
              v
      Search Hotel Rates
              |
              v
       Search Cab Rates
              |
              v
    Research Sightseeing
              |
              v
    Prepare Day-wise Itinerary
              |
              v
    Calculate Package Price
              |
              v
       Apply Markup & GST
              |
              v
    Create Quotation Document
              |
              v
       Review Quotation
              |
              v
       Send to Customer
```

Many of these activities require manual coordination across spreadsheets, supplier rate catalogs, messaging applications, and document preparation tools.

---

## Pain Points

### 1. Time-Consuming Quotation Preparation

Travel agents spend considerable time searching for hotel rates, transportation options, and sightseeing information before preparing a quotation.

This reduces the number of customer enquiries they can handle efficiently.

### 2. Manual Pricing Errors

Package pricing involves multiple components, including accommodation, transportation, sightseeing charges, markup, and GST.

Manual calculations can introduce errors that affect customer trust and business profitability.

### 3. Unstructured Customer Requirements

Customers often communicate their requirements through informal messages.

For example:

> We are four people planning a five-day Kerala trip. We need comfortable hotels, a private cab, sightseeing, and a package within our budget.

Travel agents must manually extract relevant information and identify missing details before preparing a quotation.

### 4. Delayed Customer Responses

Preparing customized quotations manually can delay responses.

Customers may approach competing travel agencies or online travel platforms while waiting for a quotation.

### 5. Inconsistent Itinerary and Quotation Formats

Different travel agents may prepare quotations using different templates, pricing formats, and levels of detail.

This creates inconsistencies in customer communication and business presentation.

### 6. Difficulty Managing Multiple Enquiries

Travel agents may receive several enquiries simultaneously.

Handling each request manually increases workload and makes it difficult to prioritize customers effectively.

### 7. Limited Pricing Transparency

Customers may receive quotations without a clear breakdown of accommodation, transportation, additional expenses, and applicable taxes.

This can create confusion and require additional communication.

---

## Proposed Solution

The Travel Package Quote Builder Agent is an AI-powered system designed to convert natural language customer travel requests into structured, priced, day-wise travel quotations.

The proposed agent will:

- Extract customer travel requirements from natural language requests.
- Identify missing or incomplete trip information.
- Generate a personalized day-wise itinerary skeleton.
- Retrieve hotel and transportation rates from configured data sources.
- Retrieve destination-specific sightseeing information.
- Calculate package prices using deterministic Python functions.
- Apply configured markup and 5% GST according to the project specification.
- Generate professional quotation PDFs.
- Present quotations to travel agents for review and approval.
- Send approved quotations through WhatsApp.

The system will use a LangGraph Plan-and-Execute architecture to separate itinerary planning from tool execution and pricing calculations.

---

## User Stories

### US-01 – Customer Trip Request Processing

**As a** travel agent,

**I want to** convert an unstructured customer travel enquiry into structured trip requirements,

**So that** I can understand the customer's needs without manually extracting every detail.

**Acceptance Criteria:**

- Extract the destination, travel dates or duration, number of travellers, budget, and preferences when provided.
- Identify missing mandatory information.
- Request clarification when essential details are unavailable.
- Avoid inventing customer requirements.
- Produce structured information for itinerary planning.

**Priority:** High

---

### US-02 – Hotel and Transportation Rate Retrieval

**As a** travel consultant,

**I want to** retrieve suitable hotel and cab options with their available rates,

**So that** I can prepare packages based on reliable pricing information.

**Acceptance Criteria:**

- Retrieve hotel options based on destination and customer preferences.
- Retrieve suitable transportation options based on traveller count.
- Use rates from configured and authorized data sources.
- Display the retrieved options and corresponding prices.
- Flag missing or unavailable rates instead of generating fictional prices.

**Priority:** High

---

### US-03 – Personalized Day-Wise Itinerary Generation

**As a** tour operator,

**I want to** generate a personalized day-wise travel itinerary,

**So that** I can provide customers with organized travel plans based on their preferences.

**Acceptance Criteria:**

- Generate an itinerary matching the requested trip duration.
- Include relevant sightseeing locations and activities.
- Consider accommodation and transportation requirements.
- Organize activities in a practical sequence.
- Allow the travel agent to review and request modifications.

**Priority:** High

---

### US-04 – Accurate Package Pricing and PDF Generation

**As a** travel agency owner,

**I want to** automatically calculate package pricing and generate professional quotation PDFs,

**So that** I can reduce manual calculation errors and maintain consistent customer communication.

**Acceptance Criteria:**

- Calculate accommodation and transportation costs using retrieved rates.
- Include applicable additional package expenses.
- Apply configured markup and 5% GST according to the project specification.
- Perform all financial calculations through the deterministic Python pricing tool.
- Generate a PDF containing the itinerary, hotel options, cab details, and pricing breakdown.
- Prevent quotation finalization when mandatory pricing information is missing.

**Priority:** High

---

### US-05 – Human Approval and Quotation Delivery

**As a** travel agent,

**I want to** review and approve the generated quotation before sending it to the customer,

**So that** I can maintain control over pricing accuracy and customer-facing communication.

**Acceptance Criteria:**

- Present the generated quotation for human review.
- Allow the travel agent to approve, reject, or request modifications.
- Require fresh approval whenever an approved quotation is modified.
- Send only the approved quotation through the configured WhatsApp integration.
- Prevent unauthorized quotation delivery.

**Priority:** Critical

---

## User Stories Summary

| ID | User | User Story | Priority |
|---|---|---|---|
| US-01 | Travel Agent | Extract structured customer requirements | High |
| US-02 | Travel Consultant | Retrieve hotel and transportation rates | High |
| US-03 | Tour Operator | Generate personalized day-wise itineraries | High |
| US-04 | Travel Agency Owner | Calculate pricing and generate quotation PDFs | High |
| US-05 | Travel Agent | Review, approve, and deliver quotations | Critical |

---

## Example Business Use Case

### Customer Request

> We are four adults planning a five-day, four-night Kerala trip. We prefer three-star hotels, a private AC cab, and sightseeing in Munnar and Alleppey. Our total budget is ₹60,000.

### Expected Agent Behaviour

1. Extract the destination, trip duration, traveller count, budget, and preferences.
2. Request missing information, such as exact travel dates.
3. Generate a five-day itinerary skeleton.
4. Retrieve suitable hotel options and their rates.
5. Retrieve suitable private cab options and transportation rates.
6. Retrieve relevant sightseeing information.
7. Calculate the package cost using the Python pricing engine.
8. Apply the configured markup and applicable GST.
9. Compare the calculated package price against the customer's budget.
10. Generate a professional quotation PDF.
11. Present the quotation to the travel agent for approval.
12. Send the quotation only after explicit human approval.

The customer's budget is a constraint, not a confirmed package price. The agent must calculate the actual quotation using retrieved rates.

---

## Scope

### In Scope

- Natural language customer request processing.
- Structured trip requirement extraction.
- Missing information detection.
- Hotel rate retrieval.
- Transportation rate retrieval.
- Sightseeing information retrieval.
- Day-wise itinerary planning.
- Deterministic package pricing.
- Markup and GST calculations.
- Quotation PDF generation.
- Human approval workflow.
- Approved quotation delivery through WhatsApp.

### Out of Scope

- Automatic hotel or flight bookings.
- Online payment processing.
- Automatic customer refunds.
- Unauthorized discounts.
- Unverified real-time hotel availability guarantees.
- Automatic quotation delivery without human approval.
- Independent financial calculations by the language model.

---

## Success Metrics

The following metrics will be used to evaluate the effectiveness of the proposed solution.

| Metric | Measurement |
|---|---|
| Quotation Preparation Time | Time required to generate a complete quotation |
| Requirement Extraction Accuracy | Percentage of customer requirements correctly extracted |
| Pricing Accuracy | Percentage of calculations matching expected results |
| Itinerary Completeness | Percentage of required itinerary details included |
| Approval Compliance | Percentage of delivered quotations with valid human approval |
| Rate Grounding | Percentage of quoted rates traceable to authorized data sources |
| PDF Generation Success | Percentage of valid requests producing usable quotation PDFs |

Actual performance values will be measured during implementation and evaluation.

---

## Expected Business Impact

The Travel Package Quote Builder Agent is expected to:

- Reduce repetitive manual work.
- Accelerate travel quotation preparation.
- Improve pricing accuracy.
- Provide consistent and professional travel itineraries.
- Improve customer response times.
- Help travel agencies handle more customer enquiries.
- Maintain human control over customer-facing communication.
- Reduce business risks associated with incorrect or fabricated prices.

---

## Business Rules and Constraints

- All prices must originate from configured data sources.
- The LLM must never invent hotel, cab, or sightseeing prices.
- All financial calculations must be performed using the `calc_package_price` Python tool.
- Markup must follow the authorized client configuration.
- GST must follow the project-defined 5% calculation rule.
- Missing mandatory information must be flagged.
- Customer information must be handled securely.
- Every customer-facing quotation requires explicit human approval before delivery.

---

## Project Principle

**AI plans. Python calculates. Humans approve.**

The Travel Package Quote Builder Agent is designed to assist travel professionals rather than replace them. Its purpose is to automate repetitive tasks while maintaining accuracy, reliability, transparency, and human control.

---

Built as part of the **Ziro.digital 20-Day Agent Internship**.