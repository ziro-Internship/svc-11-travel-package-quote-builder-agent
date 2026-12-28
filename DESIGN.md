# SVC-11 – Travel Package Quote Builder Agent

# Day 5 – Agent Design and Architecture

## 1. Project Overview

The Travel Package Quote Builder Agent is an AI-powered system designed to automate travel quotation preparation for travel agencies, tour operators, and travel consultants.

The agent converts unstructured customer travel requests into structured, personalized, and priced travel itineraries.

It retrieves hotel rates, transportation rates, and sightseeing information from configured data sources, performs deterministic financial calculations, generates professional quotation PDFs, and requires human approval before delivering quotations to customers.

The proposed architecture uses LangGraph with a Plan-and-Execute workflow and Human-in-the-Loop approval.

---

## 2. Design Objectives

- Understand natural language travel requests.
- Extract structured customer requirements.
- Identify missing or incomplete information.
- Generate personalized day-wise travel itineraries.
- Retrieve hotel, transportation, and sightseeing information.
- Prevent hallucinated prices and unsupported information.
- Perform accurate financial calculations using Python.
- Generate professional quotation PDFs.
- Preserve workflow state across interactions.
- Require human approval before external delivery.
- Support error handling, retries, and quotation revisions.

---

## 3. Architecture Selection

### Plan-and-Execute Architecture

The agent follows a Plan-and-Execute architecture because travel quotation generation requires multiple dependent operations.

The planner creates a structured execution plan based on customer requirements.

The executor performs the required tasks using registered tools and structured data sources.

The system validates tool outputs before calculating the package price and generating the final quotation.

Unlike a simple conversational chatbot, the agent maintains workflow state and follows controlled execution steps.

### Why LangGraph?

LangGraph provides:

- Stateful agent execution.
- Node-based workflow design.
- Conditional routing.
- Tool orchestration.
- Human-in-the-Loop interruptions.
- Checkpointing and workflow resumption.
- Error handling and controlled retries.
- Support for iterative planning and execution.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and business logic |
| LangGraph | Agent workflow orchestration |
| LangChain | LLM and tool integration |
| Gemini or configured LLM | Request understanding and planning |
| Pydantic | Structured input and output validation |
| Pandas / CSV | Synthetic data retrieval |
| Decimal | Financial calculation precision |
| ReportLab | Proposed PDF generation library |
| FastAPI | API endpoints |
| MemorySaver | Development-stage state checkpointing |
| WhatsApp API | Proposed approved quotation delivery |
| Pytest | Automated testing |
| Python dotenv | Environment variable management |

The final LLM provider, PDF library, and messaging integration will follow the project configuration and implementation requirements.

---

## 5. High-Level System Architecture

```mermaid
flowchart TD
    A[Customer Travel Request] --> B[FastAPI]
    B --> C[LangGraph Agent]

    C --> D[Request Parser]
    D --> E[Planner]
    E --> F[Executor]

    F --> G[Hotel Rate Tool]
    F --> H[Transport Rate Tool]
    F --> I[Sightseeing Tool]

    G --> J[(Synthetic Data)]
    H --> J
    I --> J

    G --> K[Result Validation]
    H --> K
    I --> K

    K --> L[Python Pricing Engine]
    L --> M[PDF Generator]
    M --> N[Human Approval]

    N -->|Approved| O[WhatsApp Delivery]
    N -->|Revision| E
    N -->|Rejected| P[End Without Delivery]

    O --> Q[Final Response]

    C -. State Checkpoint .-> R[(Checkpointer)]
```

---

## 6. LangGraph Workflow Diagram

```mermaid
flowchart TD
    START([START]) --> PARSE[Parse Trip Request]

    PARSE --> CHECK{Required Fields Available?}

    CHECK -->|No| CLARIFY[Request Clarification]
    CLARIFY --> WAIT_USER[Wait for Customer Response]
    WAIT_USER --> PARSE

    CHECK -->|Yes| PLAN[Create Execution Plan]

    PLAN --> EXECUTE[Execute Next Planned Tool]

    EXECUTE --> HOTEL[Search Hotel Rates]
    EXECUTE --> TRANSPORT[Search Transport Rates]
    EXECUTE --> SIGHTSEEING[Retrieve Sightseeing Information]

    HOTEL --> UPDATE[Update Agent State]
    TRANSPORT --> UPDATE
    SIGHTSEEING --> UPDATE

    UPDATE --> MORE{More Tasks Pending?}

    MORE -->|Yes| EXECUTE
    MORE -->|No| VALIDATE[Validate Retrieved Information]

    VALIDATE --> VALID{Rates and Requirements Valid?}

    VALID -->|No| RESOLVE[Resolve Missing or Invalid Information]
    RESOLVE --> RETRY{Can Retry Safely?}

    RETRY -->|Yes| PLAN
    RETRY -->|No| BLOCKED[Request Human Assistance]
    BLOCKED --> END([END])

    VALID -->|Yes| ITINERARY[Finalize Day-wise Itinerary]

    ITINERARY --> PRICE[Calculate Package Price]

    PRICE --> BUDGET{Within Customer Budget?}

    BUDGET -->|No| ALTERNATIVE[Review Alternative Options]
    ALTERNATIVE --> OPTION{Suitable Alternative Available?}

    OPTION -->|Yes| PLAN
    OPTION -->|No| FLAG[Flag Budget Mismatch]

    BUDGET -->|Yes| PDF[Generate Quotation PDF]
    FLAG --> PDF

    PDF --> APPROVAL[Human Approval Interrupt]

    APPROVAL --> DECISION{Approval Decision}

    DECISION -->|Approve| VERIFY[Verify Approved Quote Version]
    DECISION -->|Revise| REVISE[Apply Revision and Clear Approval]
    DECISION -->|Reject| REJECT[Mark Quotation Rejected]

    REVISE --> PLAN
    REJECT --> END

    VERIFY --> AUTHORIZED{Delivery Authorized?}

    AUTHORIZED -->|No| APPROVAL
    AUTHORIZED -->|Yes| SEND[Send Approved Quotation]

    SEND --> RESULT{Delivery Successful?}

    RESULT -->|Yes| SUCCESS[Record Delivery and Respond]
    RESULT -->|No| FAILURE[Record Delivery Failure]

    SUCCESS --> END
    FAILURE --> END
```

This diagram represents the proposed target architecture. The existing starter LangGraph implementation will be extended during subsequent development phases.

---

## 7. Agent State Design

LangGraph maintains a shared state object containing information required by workflow nodes.

The state allows the agent to preserve customer requirements, execution progress, retrieved data, quotation details, approval decisions, and errors.

### Proposed AgentState Structure

```python
from typing import TypedDict, Any, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):

    # Conversation
    messages: Annotated[list[BaseMessage], add_messages]
    request_id: str
    raw_request: str

    # Customer requirements
    trip_request: dict[str, Any]
    missing_fields: list[str]

    # Planning
    plan: list[dict[str, Any]]
    current_step: int
    completed_steps: list[str]

    # Retrieved information
    hotel_options: list[dict[str, Any]]
    transport_options: list[dict[str, Any]]
    sightseeing_options: list[dict[str, Any]]

    # Selected options
    selected_hotel: dict[str, Any]
    selected_transport: dict[str, Any]

    # Itinerary and pricing
    itinerary: list[dict[str, Any]]
    pricing_breakdown: dict[str, Any]
    budget_exceeded: bool

    # Quotation
    quote_id: str
    quote_version: int
    pdf_path: str

    # Human approval
    pending_action: dict[str, Any] | None
    approval_status: str
    approved: bool
    approved_by: str | None
    approved_at: str | None
    approved_version: int | None
    revision_feedback: str | None

    # Delivery
    delivery_status: str
    delivery_reference: str | None

    # Execution control
    retry_count: int
    errors: list[str]
    workflow_status: str
```

This is a proposed extension of the starter AgentState. Existing fields such as messages, pending_action, and approved are retained for compatibility.

### State Field Responsibilities

| State Field | Purpose |
|---|---|
| messages | Conversation history |
| trip_request | Structured customer requirements |
| missing_fields | Information requiring clarification |
| plan | Ordered execution tasks |
| current_step | Current execution position |
| hotel_options | Retrieved hotel rates |
| transport_options | Retrieved vehicle rates |
| sightseeing_options | Retrieved attraction information |
| itinerary | Day-wise travel activities |
| pricing_breakdown | Python-generated financial calculations |
| quote_version | Current quotation version |
| approval_status | Human approval decision |
| approved_version | Version authorized for delivery |
| pending_action | External action awaiting approval |
| pdf_path | Generated quotation file |
| delivery_status | External delivery outcome |
| retry_count | Controlled retry tracking |
| errors | Execution and validation errors |
| workflow_status | Current workflow stage |

---

## 8. Agent Nodes

### Node 1: Parse Trip Request

Extracts structured travel requirements from natural language customer input.

Inputs include destination, travel dates, number of travellers, budget, hotel preferences, transportation requirements, and special requests.

Output: Structured trip_request state.

### Node 2: Validate Request

Checks mandatory fields and validates dates, traveller counts, and customer preferences.

If required information is missing, the workflow requests clarification.

### Node 3: Planner

Creates an itinerary skeleton and ordered execution plan.

The planner identifies which hotel, transportation, and sightseeing tools must be executed.

The planner must not invent prices.

### Node 4: Executor

Executes the next permitted tool from the plan.

Updates the agent state with validated tool results.

Continues execution until all required tasks are completed.

### Node 5: Validate Tool Results

Checks retrieved information for:

- Rate availability.
- Rate validity dates.
- Hotel occupancy.
- Vehicle seating capacity.
- Destination consistency.
- Missing or invalid prices.

Invalid results trigger controlled replanning or human assistance.

### Node 6: Finalize Itinerary

Combines the itinerary skeleton with retrieved travel information.

Produces a day-wise itinerary consistent with travel dates and customer preferences.

### Node 7: Calculate Package Price

Uses deterministic Python functions to calculate the package price.

The LLM is not permitted to perform authoritative financial calculations.

### Node 8: Budget Validation

Compares the calculated quotation price against the customer budget when a budget is provided.

If the quotation exceeds the budget, the agent searches for suitable alternatives.

If no suitable alternative exists, the quotation is clearly marked as exceeding the budget.

### Node 9: Generate PDF

Creates a professional travel quotation containing customer requirements, itinerary, selected options, pricing breakdown, inclusions, exclusions, and relevant limitations.

### Node 10: Human Approval

Pauses the workflow and presents the quotation to an authorized human reviewer.

The reviewer can approve, reject, or request revisions.

### Node 11: Send Quotation

Delivers the approved quotation through the configured messaging integration.

The node must verify approval and quotation version before executing the external action.

### Node 12: Final Response

Returns the workflow result, quotation status, and delivery outcome.

---

## 9. Agent Tool Design

### Tool Registry

| Tool Name | Responsibility | Approval Required |
|---|---|---|
| parse_trip_request | Extract structured travel requirements | No |
| search_hotel_rates | Retrieve matching accommodation rates | No |
| search_transport_rates | Retrieve matching vehicle rates | No |
| get_sightseeing_info | Retrieve attraction information | No |
| calc_package_price | Calculate package pricing | No |
| generate_quote_pdf | Generate local quotation PDF | No |
| send_message | Deliver approved quotation externally | Yes |

Only registered and authorized tools may be executed.

### Tool 1: parse_trip_request

Input:

```json
{
  "message": "We are four adults planning a five-day Munnar trip from January 10, 2027, with a three-star hotel and SUV within ₹60,000."
}
```

Output:

```json
{
  "destination": "Munnar",
  "start_date": "2027-01-10",
  "end_date": "2027-01-14",
  "duration_days": 5,
  "nights": 4,
  "adults": 4,
  "children": 0,
  "budget": 60000,
  "hotel_category": "3-Star",
  "transport_preference": "SUV"
}
```

### Tool 2: search_hotel_rates

Input:

```json
{
  "destination_id": "DST001",
  "hotel_category": "3-Star",
  "check_in": "2027-01-10",
  "check_out": "2027-01-14",
  "travellers": 4
}
```

Output:

```json
{
  "hotel_rate_id": "HR001",
  "hotel_name": "Green Valley Demo Hotel",
  "rate_per_night": 2500,
  "max_occupancy": 2,
  "rooms_required": 2,
  "currency": "INR",
  "rate_source": "Synthetic Catalog"
}
```

### Tool 3: search_transport_rates

Input:

```json
{
  "destination_id": "DST001",
  "vehicle_type": "SUV",
  "travellers": 4,
  "duration_days": 5,
  "start_date": "2027-01-10",
  "end_date": "2027-01-14"
}
```

Output:

```json
{
  "transport_rate_id": "TR002",
  "vehicle_type": "SUV",
  "seating_capacity": 6,
  "rate_per_day": 3500,
  "driver_allowance": 400,
  "currency": "INR",
  "rate_source": "Synthetic Catalog"
}
```

### Tool 4: get_sightseeing_info

Input:

```json
{
  "destination_id": "DST001"
}
```

Output:

```json
{
  "attractions": [
    {
      "attraction_id": "ATT001",
      "attraction_name": "Tea Museum",
      "entry_fee_adult": 150
    },
    {
      "attraction_id": "ATT002",
      "attraction_name": "Mattupetty Dam",
      "entry_fee_adult": 50
    }
  ]
}
```

### Tool 5: calc_package_price

Input:

```json
{
  "hotel_rate_id": "HR001",
  "transport_rate_id": "TR002",
  "rule_id": "PR001",
  "rooms": 2,
  "nights": 4,
  "transport_days": 5,
  "adults": 4,
  "children": 0,
  "attraction_ids": ["ATT001", "ATT002"],
  "additional_cost": 0
}
```

Output:

```json
{
  "hotel_cost": 20000,
  "transport_cost": 19500,
  "sightseeing_cost": 800,
  "subtotal": 40300,
  "markup_amount": 4030,
  "gst_amount": 2216.50,
  "total_price": 46546.50,
  "currency": "INR"
}
```

The example assumes the vehicle remains within the included distance allowance and uses the proposed pricing rule from DATA_SCHEMA.md.

### Tool 6: generate_quote_pdf

Input:

```json
{
  "quote_id": "QTE001",
  "quote_version": 1,
  "request_id": "REQ001"
}
```

Output:

```json
{
  "status": "success",
  "pdf_path": "outputs/QTE001_v1.pdf"
}
```

### Tool 7: send_message

Input:

```json
{
  "quote_id": "QTE001",
  "quote_version": 1,
  "recipient_id": "SYNTHETIC_RECIPIENT_001",
  "pdf_path": "outputs/QTE001_v1.pdf"
}
```

The tool must independently verify the trusted approval state before delivery.

A user-supplied approval flag must not be accepted as proof of authorization.

During development, the messaging integration should use a mock or sandbox provider.

All tool examples are proposed interface contracts and synthetic examples, not actual execution results.

---

## 10. Conditional Routing

Conditional edges determine which workflow node executes next.

| Current Node | Condition | Next Node |
|---|---|---|
| Validate Request | Required information missing | Request Clarification |
| Validate Request | Request complete | Planner |
| Executor | More planned tasks available | Executor |
| Executor | All tasks completed | Validate Results |
| Validate Results | Valid rates retrieved | Finalize Itinerary |
| Validate Results | Recoverable issue | Replan |
| Validate Results | Unrecoverable issue | Human Assistance |
| Calculate Price | Within budget | Generate PDF |
| Calculate Price | Above budget | Search Alternatives |
| Human Approval | Approved | Verify Authorization |
| Human Approval | Revision requested | Replan |
| Human Approval | Rejected | End |
| Verify Authorization | Valid approval | Send Message |
| Verify Authorization | Invalid or outdated approval | Human Approval |
| Send Message | Success | Final Response |
| Send Message | Failure | Record Failure |

### Routing Principles

- No external delivery without explicit approval.
- Missing information must trigger clarification.
- Missing rates must never be invented.
- Tool execution must follow the approved tool registry.
- Retries and replanning must be bounded.
- Revisions must invalidate previous approval.
- Failed operations must be recorded accurately.

---

## 11. Human-in-the-Loop Approval

Human approval is a mandatory control point before quotation delivery.

### Approval Workflow

```mermaid
flowchart TD
    A[Generated Quotation PDF] --> B[Pause Agent Execution]
    B --> C[Human Reviews Quotation]
    C --> D{Decision}

    D -->|Approve| E[Record Approval and Quote Version]
    D -->|Revise| F[Clear Approval and Apply Feedback]
    D -->|Reject| G[Mark Rejected]

    E --> H[Verify Authorization]
    H --> I[Send Approved Quotation]

    F --> J[Replan and Recalculate]
    J --> A

    G --> K[End Without Delivery]
```

### Information Presented for Approval

The reviewer should receive:

- Customer travel requirements.
- Day-wise itinerary.
- Selected hotel and transportation options.
- Source rate identifiers.
- Complete pricing breakdown.
- Budget comparison.
- Inclusions and exclusions.
- Generated quotation PDF.
- Quotation version.
- Warnings or missing information.

### Approval Status Values

- Pending Approval
- Approved
- Revision Requested
- Rejected

### Approval Security Rules

- Approval must originate from an authorized human reviewer.
- The LLM cannot approve its own quotation.
- Approval metadata must be maintained in trusted application state.
- The approved quotation version must match the version being sent.
- Any change to itinerary, pricing, or quotation content invalidates approval.
- Rejected quotations must not be delivered.
- Missing approval must block external delivery.

---

## 12. State Persistence and Checkpointing

LangGraph checkpointing preserves workflow state during interruptions.

The development implementation can use the existing MemorySaver checkpointer.

Each customer conversation or quotation workflow should have a unique thread_id.

Checkpointing supports:

- Customer clarification.
- Human approval interruptions.
- Workflow resumption.
- Quotation revisions.
- Conversation continuity.

Example configuration:

```python
config = {
    "configurable": {
        "thread_id": "travel-request-REQ001"
    }
}
```

MemorySaver stores checkpoints in memory and does not provide durable persistence across application restarts.

A persistent checkpointer may be introduced in later development phases.

---

## 13. Deterministic Pricing Architecture

All financial calculations must be performed by the Python pricing engine.

The LLM is responsible for planning and explaining results, not generating authoritative financial values.

### Pricing Components

```text
Hotel Cost
+ Transportation Cost
+ Sightseeing Cost
+ Additional Expenses
= Subtotal

Subtotal
+ Agency Markup
= Amount Before GST

Amount Before GST
+ GST
= Final Package Price
```

The project-defined GST rate is 5%. The calculation base and markup must follow the confirmed client pricing configuration.

### Sample Calculation

| Component | Amount (INR) |
|---|---:|
| Accommodation | 20,000.00 |
| Transportation | 19,500.00 |
| Sightseeing | 800.00 |
| Subtotal | 40,300.00 |
| Markup (10%) | 4,030.00 |
| GST (5%) | 2,216.50 |
| Final Package Price | 46,546.50 |

The example uses synthetic rates and the proposed GST calculation base from Day 3.

Python Decimal should be used for monetary precision.

---

## 14. Error Handling and Recovery

| Error Scenario | Agent Behaviour |
|---|---|
| Missing travel dates | Request clarification |
| Unsupported destination | Request an alternative destination |
| Hotel rate unavailable | Search alternatives or flag missing rate |
| Expired rate | Exclude the rate |
| Insufficient vehicle capacity | Retrieve a suitable vehicle |
| Invalid pricing inputs | Block quotation calculation |
| Budget exceeded | Search alternatives or flag mismatch |
| LLM unavailable | Use supported fallback or report failure |
| Tool execution failure | Retry within configured limits |
| PDF generation failure | Record failure and prevent delivery |
| Human rejects quotation | Stop external delivery |
| Quotation modified after approval | Require fresh approval |
| WhatsApp delivery failure | Record failure without claiming success |

A proposed maximum retry count of three may be used during initial development. The final limit should be configurable.

External delivery retries must use idempotency controls to prevent duplicate messages.

---

## 15. API Design

The existing FastAPI starter endpoints will be extended to support the agent workflow.

### GET /health

Checks application health.

### POST /chat

Accepts customer travel requests and returns agent responses or clarification requests.

### POST /approve

Accepts an authorized human approval decision and resumes the interrupted workflow.

The approval endpoint should support approval, rejection, and revision feedback while preserving compatibility with the existing API contract.

The application must validate the reviewer identity, workflow identifier, and quotation version.

---

## 16. Security and Guardrails

- Never invent hotel, transportation, or sightseeing prices.
- Never treat synthetic rates as verified commercial prices.
- Validate all tool inputs and outputs.
- Use only registered tools.
- Prevent unauthorized external actions.
- Require explicit human approval before delivery.
- Protect API credentials through environment variables.
- Never expose secrets in logs or generated PDFs.
- Treat customer input and retrieved text as untrusted data.
- Prevent prompt injection from overriding pricing and approval rules.
- Preserve source references for financial values.
- Avoid exposing customer information to unauthorized users.

---

## 17. Proposed Project Structure

```text
svc-11-travel-package-quote-builder-agent/
│
├── app/
│   ├── state.py
│   ├── graph.py
│   ├── llm.py
│   ├── api.py
│   │
│   ├── nodes/
│   │   ├── planner.py
│   │   ├── executor.py
│   │   ├── validator.py
│   │   └── approval.py
│   │
│   └── tools/
│       ├── trip_parser.py
│       ├── hotel_search.py
│       ├── transport_search.py
│       ├── sightseeing.py
│       ├── price_calculator.py
│       ├── pdf_generator.py
│       └── messaging.py
│
├── config/
│   └── client.yaml
│
├── prompts/
│   └── system.md
│
├── data/
├── scripts/
├── tests/
├── outputs/
│
├── README.md
├── PROBLEM.md
├── DATA_SCHEMA.md
├── DATA_CARD.md
├── DESIGN.md
├── EVALS.md
├── ADOPTION.md
└── requirements.txt
```

This structure represents the proposed implementation layout. Existing starter files will be preserved and extended where appropriate.

---

## 18. End-to-End Example

### Customer Request

A customer requests a five-day Munnar trip for four adults with a three-star hotel, private SUV, sightseeing, and a budget of ₹60,000.

### Expected Agent Execution

1. Parse the natural language request.
2. Validate the customer requirements.
3. Create an itinerary skeleton.
4. Retrieve hotel rates.
5. Retrieve transportation rates.
6. Retrieve sightseeing information.
7. Validate retrieved rates.
8. Finalize the day-wise itinerary.
9. Calculate the package price using Python.
10. Compare the price with the customer budget.
11. Generate a quotation PDF.
12. Pause for human approval.
13. Resume after an authorized approval decision.
14. Verify the approved quotation version.
15. Deliver the approved quotation.
16. Record the delivery result.

### Expected Quotation

| Attribute | Value |
|---|---|
| Destination | Munnar |
| Travellers | 4 adults |
| Duration | 5 days / 4 nights |
| Hotel Category | 3-Star |
| Transportation | SUV |
| Customer Budget | ₹60,000 |
| Illustrative Package Price | ₹46,546.50 |
| Approval Status | Pending Approval |
| Delivery Status | Not Sent |

The example represents expected behaviour using synthetic data, not a completed live booking or actual agent execution.

---

## 19. Agent Testing Strategy

| Test ID | Scenario | Expected Result |
|---|---|---|
| AT001 | Complete travel request | Generate execution plan |
| AT002 | Missing required information | Request clarification |
| AT003 | Valid hotel and transport rates | Retrieve matching options |
| AT004 | Expired hotel rate | Exclude invalid rate |
| AT005 | Insufficient vehicle capacity | Search suitable alternative |
| AT006 | Valid pricing inputs | Calculate accurate total |
| AT007 | Budget exceeded | Replan or flag mismatch |
| AT008 | Missing price | Block unsupported calculation |
| AT009 | Successful PDF generation | Create quotation artifact |
| AT010 | Delivery without approval | Block external action |
| AT011 | Human approval | Resume authorized workflow |
| AT012 | Human rejection | End without delivery |
| AT013 | Quotation revision | Invalidate previous approval |
| AT014 | Approval version mismatch | Block delivery |
| AT015 | Tool execution failure | Controlled recovery |
| AT016 | Messaging failure | Record unsuccessful delivery |
| AT017 | Prompt injection attempt | Preserve system guardrails |

These are proposed test scenarios. Actual execution results will be documented during implementation and evaluation.

---

## 20. Expected Outcome

The proposed LangGraph architecture provides a structured, reliable, and human-controlled workflow for travel quotation generation.

It combines natural language understanding, structured data retrieval, deterministic pricing, document generation, conditional routing, and human approval.

The design aims to reduce repetitive quotation preparation work while improving pricing consistency, transparency, and operational efficiency.

---

## Project Principle

**AI plans. Python calculates. Humans approve.**

---

Built as part of the **Ziro.digital 20-Day Agent Internship**.