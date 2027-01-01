# SVC-11 · Travel Package Quote Builder Agent

> An AI-powered agent that helps travel agencies automate the process of converting customer trip requests into professional, priced, day-wise travel itineraries with hotel options, cab services, sightseeing details, and downloadable quotation PDFs.

Built as part of the **Ziro.digital 20-Day Agent Internship**.

---

## Who Uses It

The primary users are:

- **Travel Agents:** Who want to reduce the time spent manually preparing travel quotations.
- **Travel Agency Owners:** Who need to improve operational efficiency and handle more customer enquiries.
- **Tour Operators:** Who create customized travel packages based on customer requirements.
- **Travel Consultants:** Who need accurate, consistent, and professional travel quotations.

### Problem

Travel agents receive multiple customer enquiries every day but often spend hours manually preparing customized travel packages.

Manually preparing quotations creates several challenges:

- Time-consuming hotel and cab rate searches.
- Repetitive calculations using spreadsheets.
- Errors in package pricing, markup, and GST calculations.
- Delayed responses to customer enquiries.
- Inconsistent travel itinerary formats.
- Difficulty managing multiple customer requests simultaneously.
- Loss of potential bookings to online travel agencies (OTAs).

The agent addresses these problems through AI-powered request processing, automated rate retrieval, deterministic pricing calculations, itinerary generation, and human approval.

---

## What It Does

- **Parses Customer Trip Requests:** Extracts destination, travel dates, number of travellers, budget, and customer preferences from natural language requests.
- **Generates Itinerary Plans:** Creates structured day-wise travel itinerary skeletons based on customer requirements.
- **Searches Hotel Rates:** Retrieves suitable hotel options and accommodation prices from available rate catalogs.
- **Searches Transport Rates:** Retrieves cab options, vehicle categories, and transportation costs.
- **Retrieves Sightseeing Information:** Identifies relevant tourist attractions and activities for the selected destination.
- **Calculates Package Pricing:** Uses deterministic Python functions to calculate accommodation, transportation, applicable additional expenses, markup, and GST.
- **Generates Quotation PDFs:** Produces professional travel quotation documents containing itinerary details, hotel options, cab information, and package pricing.
- **Human-in-the-Loop Approval:** Allows travel agents to review, edit, approve, or reject generated quotations.
- **Sends Approved Quotations:** Delivers approved travel quotations to customers through WhatsApp.
- **Tracks Quotation Analytics:** A proposed feature for monitoring quotation activity, processing time, approval rates, and operational efficiency.

---

## How It Works

The agent follows a structured Plan-and-Execute workflow:

```text
       Customer Trip Request
                |
                v
        Parse Trip Request
                |
                v
       Validate Requirements
                |
                v
          AI Planner
                |
                v
    Generate Itinerary Skeleton
                |
                v
          Tool Executor
                |
      +---------+---------+
      |         |         |
      v         v         v
    Hotel      Cab    Sightseeing
    Rates     Rates      Details
      |         |         |
      +---------+---------+
                |
                v
     Python Price Calculator
                |
                v
      Apply Markup and GST
                |
                v
     Generate Quotation PDF
                |
                v
      Human Approval Required
                |
          +-----+-----+
          |           |
        Reject      Approve
          |           |
          v           v
       Revise     Send Quote
       / Stop     via WhatsApp
                      |
                      v
                     END
```

### Agent Workflow

1. Receive a customer's travel enquiry.
2. Extract structured travel requirements from the request.
3. Validate required information and identify missing details.
4. Generate a day-wise itinerary skeleton using the AI planner.
5. Retrieve suitable hotel options and their rates.
6. Retrieve cab and transportation rates.
7. Retrieve relevant sightseeing information.
8. Calculate package pricing using deterministic Python functions.
9. Apply configured markup and 5% GST according to the project specification.
10. Generate a professional quotation PDF.
11. Present the quotation to the travel agent for review.
12. Wait for explicit human approval.
13. Send the approved quotation to the customer through WhatsApp.

**Important:** The agent never sends a quotation without explicit human approval. The LLM must never independently calculate or invent package prices.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10+ |
| Agent Orchestration | LangGraph |
| Agent Architecture | Plan-and-Execute |
| LLM Integration | Provider to be selected |
| LLM Framework | LangChain |
| Backend API | FastAPI |
| API Server | Uvicorn |
| Data Validation | Pydantic |
| Data Sources | JSON / Rate Catalogs / Spreadsheets |
| Client Configuration | YAML |
| Pricing Engine | Deterministic Python Functions |
| PDF Generation | Python PDF Library – to be selected |
| External Integration | WhatsApp – planned |
| Environment Management | Python venv / python-dotenv |
| Synthetic Data Generation | Faker |
| Testing | Pytest / HTTPX |
| Version Control | Git and GitHub |
| Deployment | Docker |

---

## Agent Architecture

The agent is designed around a Plan-and-Execute architecture using LangGraph.

This architecture separates itinerary planning from tool execution, ensuring that the language model focuses on understanding customer requirements while dedicated tools handle data retrieval and financial calculations.

### Planner

The planner is responsible for:

- Understanding customer travel requirements.
- Identifying missing information.
- Creating a day-wise itinerary skeleton.
- Determining which tools need to be executed.
- Organizing travel activities according to customer preferences.

### Executor

The executor is responsible for:

- Calling hotel rate lookup tools.
- Calling transport rate lookup tools.
- Retrieving sightseeing information.
- Executing deterministic pricing calculations.
- Generating quotation documents.
- Preparing the quotation for human approval.

### Architecture Workflow

```text
       Customer Request
              |
              v
          Agent State
              |
              v
          AI Planner
              |
              v
       Structured Plan
              |
              v
        Tool Executor
              |
              v
       Retrieve Real Data
              |
              v
      Python Calculations
              |
              v
       Quote Generation
              |
              v
        Human Approval
              |
              v
        Quote Delivery
```

The existing starter repository contains a LangGraph tool-calling and approval loop with a MemorySaver checkpointer. This starter workflow will be extended into the project-specific Plan-and-Execute architecture during implementation.

---

## Agent Tools

The agent will use dedicated tools to perform specific operations.

| Tool | Responsibility |
|---|---|
| `parse_trip_request` | Extract structured customer travel requirements |
| `search_hotel_rates` | Retrieve available hotel options and accommodation rates |
| `search_transport_rates` | Retrieve cab options and transportation rates |
| Sightseeing Lookup | Retrieve destination-specific attractions and activities |
| `calc_package_price` | Calculate package pricing, markup, and GST using Python |
| PDF Generator | Generate a professional travel quotation document |
| `send_message` | Send an approved quotation through the configured communication channel |

Tool names and interfaces may evolve according to the project specification.

### Knowledge and Data Sources

The agent will use structured travel-related data sources containing:

- Hotel names and locations.
- Hotel categories and room types.
- Accommodation rates.
- Cab and vehicle categories.
- Transportation rates.
- Destination information.
- Tourist attractions.
- Sightseeing details.
- Client-specific pricing rules.
- Applicable markup and tax configuration.

The agent must retrieve pricing information from configured data sources rather than inventing prices.

---

## Pricing and Calculation Engine

Financial accuracy is a critical requirement of the Travel Package Quote Builder Agent.

All package calculations must be performed using deterministic Python functions.

### Pricing Components

The pricing engine will handle:

- Accommodation costs.
- Transportation costs.
- Applicable sightseeing charges.
- Additional configured expenses.
- Client-specific markup.
- GST at 5%, according to the project specification.
- Final package quotation amount.

### Pricing Workflow

```text
        Retrieved Hotel Rates
                  |
                  v
       Retrieved Transport Rates
                  |
                  v
       Additional Package Costs
                  |
                  v
          Python Calculator
                  |
                  v
           Calculate Subtotal
                  |
                  v
        Apply Configured Markup
                  |
                  v
          Apply Applicable GST
                  |
                  v
          Final Package Price
```

The exact markup rules, tax calculation base, and rounding policy must follow the confirmed client configuration and project specification.

### Golden Rule

**The LLM must never calculate package prices, markup, or GST.**

The language model is responsible for understanding requests, planning itineraries, and explaining results.

All financial calculations must be handled by the `calc_package_price` Python tool.

The agent must never:

- Invent hotel or transportation prices.
- Estimate unavailable rates without authorization.
- Perform financial calculations through LLM-generated arithmetic.
- Apply unauthorized discounts or markup.
- Generate unsupported final package prices.

If required pricing information is unavailable, the agent must flag the missing information for review.

---

## Human-in-the-Loop

Human approval is a mandatory part of the system.

Travel agents will be able to:

- Review AI-generated itineraries.
- Verify selected hotel and cab options.
- Review package pricing.
- Edit customer requirements.
- Request itinerary regeneration.
- Approve quotations.
- Reject quotations.
- Review missing or inconsistent pricing information.

If a quotation is modified after approval, the updated quotation must receive fresh approval before being sent.

The agent must never send a quotation to a customer through WhatsApp without explicit human authorization.

---

## Quotation PDF

The agent will generate a professional travel quotation PDF based on retrieved travel data and verified pricing calculations.

### Expected PDF Contents

- Travel agency information.
- Customer trip details.
- Destination and travel dates.
- Number of travellers.
- Day-wise travel itinerary.
- Hotel and accommodation options.
- Cab and transportation details.
- Sightseeing information.
- Package inclusions and exclusions.
- Detailed pricing breakdown.
- Applicable markup and GST.
- Final package price.
- Relevant terms and conditions.

The PDF should present accurate and consistent information in a customer-friendly format.

---

## Project Structure

```text
svc-11-travel-package-quote-builder-agent/
│
├── app/
│   ├── api.py
│   ├── state.py
│   ├── graph.py
│   ├── llm.py
│   └── tools/
│       ├── __init__.py
│       └── example_tool.py
│
├── config/
│   └── client.yaml
│
├── prompts/
│   └── system.md
│
├── data/
│   └── sample.json
│
├── scripts/
│   └── generate_data.py
│
├── tests/
├── evals/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── PROBLEM.md
├── DESIGN.md
├── DATA_SCHEMA.md
├── DATA_CARD.md
├── EVALS.md
├── ADOPTION.md
└── README.md
```

*This structure represents the initial starter repository and will evolve as implementation progresses.*

---

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ziro-Internship/svc-11-travel-package-quote-builder-agent.git

cd svc-11-travel-package-quote-builder-agent
```

### 2. Check Python Version

```bash
python --version
```

Ensure that Python 3.10 or above is installed and compatible with the project dependencies.

### 3. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
python -m venv .venv

.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python -m venv .venv

source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

### 5. Configure Environment Variables

Copy the example environment configuration.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Only copy the template if a local `.env` file does not already exist.

Configure the required model provider and API credentials according to the project requirements.

The starter application provides an OfflineLLM fallback for initial development and testing without an external LLM API key.

**Never commit `.env` or expose API keys.**

### 6. Configure Client Settings

Verify that the following file exists:

```text
config/client.yaml
```

The configuration file contains client-specific parameters such as:

- Client name.
- Business type.
- City.
- Currency.
- Actions requiring human approval.

Travel-specific pricing rules and markup settings will be added after confirmation of the client requirements.

### 7. Run the Application

Start the FastAPI backend:

```bash
uvicorn app.api:app --reload
```

Access the application health endpoint:

```text
http://127.0.0.1:8000/health
```

Access the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Available API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks application health |
| `/chat` | POST | Processes user messages |
| `/approve` | POST | Handles human approval decisions |

*Application endpoints and run commands may evolve as implementation progresses.*

---

## Testing

Run the test suite:

```bash
python -m pytest -q
```

Testing will cover:

- Customer trip request parsing.
- Missing travel information detection.
- Hotel rate retrieval.
- Transportation rate retrieval.
- Sightseeing information retrieval.
- Day-wise itinerary generation.
- Package pricing calculations.
- Markup calculations.
- GST calculations.
- Quotation PDF generation.
- Human approval workflow.
- WhatsApp delivery safeguards.
- Missing or invalid rate handling.
- Prevention of fabricated pricing information.

---

## Analytics

A proposed analytics component will provide insights into travel quotation operations.

| Metric | Description |
|---|---|
| Total Requests | Number of customer trip enquiries received |
| Quotes Generated | Total number of quotations prepared |
| Approved Quotes | Number of quotations approved by travel agents |
| Rejected Quotes | Number of quotations rejected during review |
| Quotes Sent | Number of approved quotations delivered |
| Average Quote Time | Average time required to prepare a quotation |
| Approval Rate | Percentage of reviewed quotations approved |
| Time Saved | Estimated reduction in manual quotation preparation time |
| Pricing Errors | Number of detected pricing inconsistencies |

Analytics and dashboard implementation will depend on the final project scope.

---

## Expected Business Impact

The Travel Package Quote Builder Agent is designed to:

- Reduce manual quotation preparation time.
- Minimize repetitive spreadsheet-based calculations.
- Improve pricing accuracy and consistency.
- Help travel agents respond to enquiries faster.
- Improve the professional presentation of travel quotations.
- Allow travel agencies to handle more customer requests.
- Reduce potential booking losses caused by delayed responses.
- Maintain human control over customer-facing communication.

Actual time savings and operational improvements will be measured during project evaluation.

---

## Security and Reliability

The system is designed around the following principles:

- Secure API key and credential management.
- Environment-based configuration.
- Protection of customer travel information.
- Client-specific configuration and data isolation.
- Deterministic financial calculations.
- Validation of hotel and transportation rates.
- Human approval before external communication.
- Prevention of fabricated prices.
- Error handling and retry mechanisms.
- Approval and quotation delivery audit logs.
- Protection against prompt injection in customer requests.
- No unauthorized disclosure of customer information.
- No automatic quotation delivery without human approval.

---

## Development Roadmap

| Day | Milestone |
|---|---|
| Day 1 | Kickoff, repository setup, and Python environment |
| Day 2 | Problem definition and user requirements |
| Day 3 | Data schema and travel data modeling |
| Day 4 | Synthetic travel data generation |
| Day 5 | Agent architecture and workflow design |
| Day 6–7 | Tool development and tool testing |
| Day 8 | LLM integration and prompt engineering |
| Day 9–11 | LangGraph Plan-and-Execute implementation |
| Day 12 | FastAPI integration |
| Day 13 | Human approval workflow |
| Day 14–15 | Agent evaluation and testing |
| Day 16 | Docker and deployment |
| Day 17 | Client adoption and configuration |
| Remaining Days | Integration, improvements, and final demonstration |

*This is a proposed roadmap adapted to the 20-day internship structure and may be updated according to official daily assignments.*

---

## Project Principle

**AI plans. Python calculates. Humans approve.**

The purpose of this agent is not to replace travel agents. It is to reduce repetitive work, improve quotation accuracy, accelerate customer responses, and help travel businesses operate more efficiently while keeping travel agents in control of every customer-facing quotation.

---

## Acknowledgements

Built as part of the **Ziro.digital 20-Day Agent Internship**.

Learning and applying Agentic AI concepts with support from **Ziro.digital** and **SocialPrachar**.

#BuildInPublic #AgenticAI #LangGraph #ZiroAgentInternship #TravelTech


---

## Day 12: Web Chat Channel (TravelQuote AI)

TravelQuote AI provides a browser-based customer web chat interface and a protected travel agency staff approval panel served directly from FastAPI (`app/api.py`) using plain HTML, CSS, and JavaScript (no Node.js or frontend build step required).

### Start the Server (Recommended: Port 8002)

Configure `ADMIN_API_TOKEN` in your local `.env` (or environment) to enable protected staff approvals, then use the reliable PowerShell startup script:

```powershell
$env:ADMIN_API_TOKEN = "your-local-admin-token"
.\scripts\start_web.ps1
```

Or run Uvicorn directly with the virtual environment Python:

```powershell
.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8002 --log-level debug
```

To use a different port (without terminating unrelated processes):

```powershell
.\scripts\start_web.ps1 -Port 8003
```

> If `ADMIN_API_TOKEN` is not configured, admin endpoints fail closed with HTTP `503`.

### Health Verification

```powershell
Invoke-RestMethod http://127.0.0.1:8002/health
```

Expected response: `{"ok": true}` (JSON) / `ok : True`.

### URLs

| URL | Description |
|---|---|
| `http://127.0.0.1:8002/` | Customer web chat interface (`TravelQuote AI`) |
| `http://127.0.0.1:8002/admin` | Protected staff approval panel |
| `http://127.0.0.1:8002/health` | Health check (`{"ok": true}`) |
| `http://127.0.0.1:8002/docs` | Interactive OpenAPI documentation |

### Supported Customer Interactions

- **Greetings:** `Hi`, `Hello`, `Good morning`
- **Trip planning & follow-ups:** `Plan a 5-day Munnar trip for four adults.`, `Give me a travel plan for five members.`
- **Traveller count updates:** `Make it five members.`, `All five are adults.`, `4 adults and 1 child`
- **Hotel catalog & rates:** `Show me hotels in Munnar.`, `What are the three-star hotel prices in Munnar?`
- **Preferences:** `I prefer a three-star hotel and private AC SUV.`
- **Transportation & sightseeing:** `What transport options are available in Munnar?`, `What places can we visit in Munnar?`
- **Day-wise itinerary:** `Show me the day-wise itinerary.` (renders readable day cards with nested activities)
- **RAG policy Q&A:** `What is the cancellation policy?`, `What are the hotel check-in requirements?`
- **Quotation generation & approval:** Generates deterministic INR quotes, creates draft PDFs, and requires staff approval at `/admin` before delivery.

### Troubleshooting

- **Port already in use:** `scripts\start_web.ps1` detects occupied ports and prints the owning PID(s) without killing unrelated processes. Run `.\scripts\start_web.ps1 -Port 8003` to use another free port.
- **LLM provider unavailable / offline testing:** Set `LLM_MODEL=` (empty) in your environment to use the deterministic `OfflineLLM` fallback without external API calls.
- **Admin approval returns HTTP 503:** Set `ADMIN_API_TOKEN` in `.env` or your shell before starting Uvicorn.
- **Check dependencies:** Run `.venv\Scripts\python.exe -m pip check`.

### Key Endpoints

- `GET /` — Serves `app/static/index.html`
- `GET /admin` — Serves `app/static/admin.html` (auth gate shell; no secrets embedded)
- `GET /static/*` — Serves CSS/JS frontend assets (`outputs/` is **not** publicly mounted)
- `POST /api/sessions` — Creates an isolated customer conversation session (`HttpOnly` cookie + CSRF token)
- `GET /api/sessions/{thread_id}` — Reads session status (requires session ownership or admin auth)
- `POST /chat` — Sends customer messages to the existing LangGraph travel agent & RAG policy Q&A
- `POST /approve` — Travel quotation approval endpoint (`approve`, `revise`, `reject`); requires admin auth for travel quotations
- `POST /api/admin/login` / `POST /api/admin/logout` — Staff authentication using `ADMIN_API_TOKEN`
- `GET /api/admin/quotations` — Staff review queue (admin auth required)
- `GET /api/admin/quotations/{quote_id}/pdf` — Staff draft/approved PDF review (admin auth required)
- `GET /api/quotes/{quote_id}/pdf` — Customer PDF download (session owner + approved version only; path-traversal protected)
- `POST /api/admin/payments/authorize` — Separate sandbox payment authorization (admin auth required)

### Example Customer Conversation

1. `Plan a 5-day Munnar trip for four adults.` → Agent asks for missing travel dates.
2. `My budget is INR 60000.` → Agent preserves destination, traveller count, and budget.
3. `What is the cancellation policy?` → Agent answers using synthetic policy documents with source citations without losing clarification state.
4. `From 2027-01-10 to 2027-01-14, 3-star hotel and AC SUV.` → Agent runs deterministic pricing, generates a draft PDF, and pauses for staff approval.
5. Agency staff signs in at `/admin` and clicks **Approve & Send**, **Request Revision**, or **Reject**.

### Testing & Demo

```bash
python -m pip check
python -m pytest -q tests/test_api.py tests/test_web_channel.py tests/test_channel_integration.py
python scripts/demo_channel.py
```

### Current Limitations

- `MemorySaver`, session ownership records, admin sessions, and quotation index are process-local in-memory stores for local demonstration and do not persist across server restarts.
- External WhatsApp delivery and payment requests remain strictly mocked/sandboxed.
- Browser `sessionStorage` stores only the opaque `thread_id` for tab reload convenience; no API keys, admin tokens, or personal data are stored in `localStorage`.
- Production deployments must use persistent storage, HTTPS/TLS (`Secure` cookies), and SSO/JWT/RBAC authentication.

---

## Day 13: Application Polish, Edge Case Handling, Error Recovery & Regression Testing

Day 13 hardens TravelQuote AI across API validation, natural language edge cases, centralized error handling, bounded retries, tool/RAG/PDF resilience, approval guardrails, and frontend error safety.

### Bounded Retry Configuration (`app/retry.py`)

Only transient failures (timeouts, temporary network errors, HTTP `429` rate limits, HTTP `5xx` server errors, and `TransientError`) are retried. Permanent failures (invalid credentials, HTTP `400`/`401`/`403`/`404`/`422`, validation errors, permission errors, missing files) and non-idempotent external actions (`idempotent=False`) are **never** retried automatically.

| Environment Variable | Default | Description |
|---|---|---|
| `RETRY_MAX_ATTEMPTS` | `3` | Maximum attempts including the initial call |
| `RETRY_INITIAL_DELAY` | `1.0` | Initial backoff delay in seconds |
| `RETRY_BACKOFF_MULTIPLIER` | `2.0` | Exponential backoff multiplier |
| `RETRY_MAX_DELAY` | `8.0` | Maximum delay cap in seconds (also caps `Retry-After`) |

### Key Reliability & Security Enhancements

- **Input validation:** Enforces non-empty/bounded messages, valid traveller counts and consistency (`total_travellers == adults + children`), finite positive budgets (rejecting `NaN`/`Infinity`), valid date ranges, and optional past-date rejection (`reject_past_dates=True`).
- **Natural language edge cases:** Handles `"Plan a trip to Munnr."` (typo suggestions), `"Make it a 3-day trip."` (duration update without overwriting travellers), `"Actually, I want Goa instead of Munnar."` (destination swap preserving saved trip fields), `"I don't know my travel dates yet."`, `"Suggest somewhere within my budget."`, and `"Cancel my previous request."` / `"Start a new trip."`.
- **Centralized error responses:** Returns consistent JSON error payloads with `error_code` and safe customer-facing `detail` messages (no stack traces or secrets exposed).
- **Data, RAG & PDF resilience:** Handles malformed CSV files, duplicate primary keys, corrupted/out-of-sync FAISS indexes, and cleans up partially written PDFs on generation errors.
- **Frontend safety:** Filters accidental stack traces, `[object Object]`, `undefined`, and `NaN` in `chat.js`, and adds bounded request timeouts (`AbortController`) to `admin.js`.

### Running Reliability & Full Regression Tests

```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q tests/test_edge_cases.py tests/test_error_handling.py tests/test_retries.py tests/test_security.py
.venv\Scripts\python.exe -m pytest -q --tb=long
```
