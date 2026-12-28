# SVC-11 · Travel Package Quote Builder Agent

## Synthetic Data Schema Design

### Overview

The Travel Package Quote Builder Agent requires structured travel-related data to understand customer requirements, retrieve hotel and transportation rates, generate personalized itineraries, calculate package pricing, and prepare professional quotation PDFs.

The purpose of this data schema is to establish a consistent and reliable data foundation for the agent's tools and LangGraph Plan-and-Execute workflow.

Synthetic data will be used during development and evaluation to simulate realistic travel agency operations without exposing actual customer information or relying on live supplier systems.

All sample records and prices in this document are fictional and intended exclusively for development and testing.

---

## Data Design Objectives

- Establish structured datasets for travel quotation generation.
- Maintain consistent identifiers across related datasets.
- Enable reliable hotel and transportation rate retrieval.
- Support personalized day-wise itinerary generation.
- Ensure deterministic package pricing calculations.
- Prevent the language model from inventing prices.
- Support human approval and quotation delivery.
- Enable repeatable agent testing and evaluation.
- Protect customer information through synthetic data generation.

---

## Dataset Overview

| Dataset | Description | Proposed Record Count |
|---|---|---:|
| destinations | Destination master information | 10 |
| trip_requests | Synthetic customer travel requests | 100 |
| hotel_rates | Hotel details and accommodation rates | 100 |
| transport_rates | Vehicle categories and transportation rates | 60 |
| sightseeing | Tourist attractions and activity information | 80 |
| pricing_rules | Client-specific markup and tax rules | 5 |
| quotations | Generated quotation test records | 50 |
| itinerary | Day-wise itinerary activity records | 250 |
| **Total** | **Proposed synthetic records** | **655** |

Record counts are proposed targets for synthetic data generation and do not represent existing generated datasets.

---

## Data Storage Format

The proposed datasets will be stored in CSV format for initial development and testing.

```text
data/
├── destinations.csv
├── trip_requests.csv
├── hotel_rates.csv
├── transport_rates.csv
├── sightseeing.csv
├── pricing_rules.csv
├── quotations.csv
└── itinerary.csv
```

JSON may be used for structured agent inputs, tool responses, and quotation outputs.

Client-specific configuration will be maintained in:

```text
config/client.yaml
```

The final storage format will follow the official project requirements and existing repository structure.

---

## 1. Destinations Dataset

**File:** `destinations.csv`

**Purpose:** Stores destination master information used by itinerary planning and travel rate retrieval tools.

**Primary Key:** `destination_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| destination_id | String | Unique destination identifier |
| destination_name | String | Destination name |
| state | String | State or region |
| country | String | Country name |
| destination_type | String | Beach, hill station, heritage, or other category |
| recommended_days | Integer | Suggested trip duration |
| best_season | String | Recommended travel season |
| description | String | Short destination description |
| is_active | Boolean | Whether the destination is supported |

### Sample Rows

| destination_id | destination_name | state | country | destination_type | recommended_days | best_season | description | is_active |
|---|---|---|---|---|---:|---|---|---|
| DST001 | Munnar | Kerala | India | Hill Station | 3 | Sep–Mar | Tea plantations and mountain scenery | True |
| DST002 | Alleppey | Kerala | India | Backwaters | 2 | Oct–Mar | Backwaters and houseboat experiences | True |
| DST003 | Goa | Goa | India | Beach | 4 | Nov–Feb | Beaches and coastal attractions | True |
| DST004 | Ooty | Tamil Nadu | India | Hill Station | 3 | Oct–Jun | Gardens and mountain landscapes | True |
| DST005 | Jaipur | Rajasthan | India | Heritage | 3 | Oct–Mar | Palaces and historical attractions | True |

---

## 2. Trip Requests Dataset

**File:** `trip_requests.csv`

**Purpose:** Stores synthetic customer enquiries and structured travel requirements extracted from natural language requests.

**Primary Key:** `request_id`

**Foreign Key:** `destination_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| request_id | String | Unique customer request identifier |
| customer_id | String | Synthetic customer identifier |
| customer_name | String | Fictional customer name |
| raw_request | Text | Original natural language travel enquiry |
| destination_id | String | Requested destination identifier |
| start_date | Date | Trip starting date |
| end_date | Date | Trip ending date |
| duration_days | Integer | Number of travel days |
| nights | Integer | Number of accommodation nights |
| adults | Integer | Number of adult travellers |
| children | Integer | Number of child travellers |
| budget | Decimal | Total customer budget |
| hotel_category | String | Preferred hotel category |
| transport_preference | String | Preferred vehicle category |
| special_requirements | Text | Additional customer preferences |
| request_status | String | Current request status |
| created_at | DateTime | Request creation timestamp |

### Sample Rows – Travel Requirements

| request_id | customer_id | destination_id | start_date | end_date | duration_days | nights | adults | children | budget |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| REQ001 | CUST001 | DST001 | 2027-01-10 | 2027-01-14 | 5 | 4 | 4 | 0 | 60000 |
| REQ002 | CUST002 | DST003 | 2027-02-05 | 2027-02-08 | 4 | 3 | 2 | 0 | 35000 |
| REQ003 | CUST003 | DST004 | 2027-03-12 | 2027-03-14 | 3 | 2 | 2 | 2 | 40000 |

### Sample Rows – Customer Preferences

| request_id | customer_name | hotel_category | transport_preference | special_requirements | request_status |
|---|---|---|---|---|---|
| REQ001 | Customer A | 3-Star | SUV | Breakfast included | Pending |
| REQ002 | Customer B | 4-Star | Sedan | Beachside hotel | Pending |
| REQ003 | Customer C | 3-Star | SUV | Family-friendly activities | Pending |

### Sample Natural Language Request

> We are four adults planning a five-day Munnar trip from January 10, 2027. We need a three-star hotel, a private SUV, breakfast, and sightseeing within a total budget of ₹60,000.

The `parse_trip_request` tool will convert this request into structured travel information.

---

## 3. Hotel Rates Dataset

**File:** `hotel_rates.csv`

**Purpose:** Stores synthetic hotel accommodation rates used by the hotel search and pricing tools.

**Primary Key:** `hotel_rate_id`

**Foreign Key:** `destination_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| hotel_rate_id | String | Unique hotel rate identifier |
| hotel_id | String | Hotel identifier |
| hotel_name | String | Fictional hotel name |
| destination_id | String | Hotel destination |
| hotel_category | String | Hotel star category |
| room_type | String | Standard, Deluxe, or Suite |
| max_occupancy | Integer | Maximum guests per room |
| rate_per_night | Decimal | Price per room per night |
| meal_plan | String | Included meal plan |
| valid_from | Date | Rate validity start date |
| valid_to | Date | Rate validity end date |
| currency | String | Currency code |
| rate_source | String | Source of the rate |
| is_active | Boolean | Whether the rate can be used |

### Sample Rows

| hotel_rate_id | hotel_id | hotel_name | destination_id | hotel_category | room_type | max_occupancy | rate_per_night | meal_plan |
|---|---|---|---|---|---|---:|---:|---|
| HR001 | HTL001 | Green Valley Demo Hotel | DST001 | 3-Star | Deluxe | 2 | 2500 | Breakfast |
| HR002 | HTL002 | Mountain View Demo Resort | DST001 | 4-Star | Deluxe | 2 | 4200 | Breakfast |
| HR003 | HTL003 | Coastal Breeze Demo Hotel | DST003 | 3-Star | Standard | 2 | 3000 | Breakfast |
| HR004 | HTL004 | Ocean View Demo Resort | DST003 | 4-Star | Suite | 3 | 5500 | Breakfast |
| HR005 | HTL005 | Hill Retreat Demo Hotel | DST004 | 3-Star | Family | 4 | 3800 | Breakfast |

### Sample Rate Metadata

| hotel_rate_id | valid_from | valid_to | currency | rate_source | is_active |
|---|---|---|---|---|---|
| HR001 | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| HR002 | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| HR003 | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| HR004 | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| HR005 | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |

### Business Rules

- Hotel rates must be retrieved from the configured dataset.
- Rates must be valid for the requested accommodation dates.
- Room occupancy must accommodate the total number of travellers.
- Room prices are calculated per room per night.
- Inactive or expired rates must not be used.
- A rate record does not guarantee actual room availability.

---

## 4. Transport Rates Dataset

**File:** `transport_rates.csv`

**Purpose:** Stores vehicle categories, passenger capacities, and synthetic transportation rates.

**Primary Key:** `transport_rate_id`

**Foreign Key:** `destination_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| transport_rate_id | String | Unique transport rate identifier |
| vehicle_id | String | Vehicle identifier |
| destination_id | String | Supported destination |
| vehicle_type | String | Sedan, SUV, or Tempo Traveller |
| seating_capacity | Integer | Maximum passenger capacity |
| rate_type | String | Per-day or per-kilometre pricing |
| rate_per_day | Decimal | Daily vehicle rental rate |
| rate_per_km | Decimal | Applicable per-kilometre rate |
| included_km_per_day | Integer | Included daily travel distance |
| extra_km_rate | Decimal | Additional kilometre charge |
| driver_allowance | Decimal | Applicable daily driver allowance |
| ac_available | Boolean | Air conditioning availability |
| valid_from | Date | Rate validity start date |
| valid_to | Date | Rate validity end date |
| currency | String | Currency code |
| rate_source | String | Source of transportation rate |
| is_active | Boolean | Whether the rate can be used |

### Sample Rows

| transport_rate_id | vehicle_id | destination_id | vehicle_type | seating_capacity | rate_type | rate_per_day | included_km_per_day | extra_km_rate | driver_allowance |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| TR001 | VEH001 | DST001 | Sedan | 4 | Per Day | 2500 | 100 | 12 | 300 |
| TR002 | VEH002 | DST001 | SUV | 6 | Per Day | 3500 | 100 | 15 | 400 |
| TR003 | VEH003 | DST003 | Sedan | 4 | Per Day | 2800 | 100 | 13 | 300 |
| TR004 | VEH004 | DST004 | SUV | 6 | Per Day | 3200 | 100 | 15 | 400 |
| TR005 | VEH005 | DST005 | Tempo Traveller | 12 | Per Day | 5500 | 150 | 20 | 500 |

### Sample Rate Metadata

| transport_rate_id | rate_per_km | ac_available | valid_from | valid_to | currency | rate_source | is_active |
|---|---|---|---|---|---|---|---|
| TR001 | NULL | True | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| TR002 | NULL | True | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| TR003 | NULL | True | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| TR004 | NULL | True | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |
| TR005 | NULL | True | 2027-01-01 | 2027-03-31 | INR | Synthetic Catalog | True |

### Business Rules

- Vehicle capacity must accommodate the requested number of travellers.
- Transportation rates must be valid for the requested travel dates.
- The pricing engine must follow the selected rate type.
- Daily rental and per-kilometre rates must not be incorrectly combined.
- Additional distance charges must be calculated only when applicable.
- Missing distance information must be flagged if required for final pricing.
- Driver allowance must be included when specified as an additional charge.

---

## 5. Sightseeing Dataset

**File:** `sightseeing.csv`

**Purpose:** Stores destination-specific tourist attractions and activity information used for itinerary planning.

**Primary Key:** `attraction_id`

**Foreign Key:** `destination_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| attraction_id | String | Unique attraction identifier |
| destination_id | String | Destination identifier |
| attraction_name | String | Tourist attraction name |
| attraction_type | String | Nature, beach, heritage, or other category |
| visit_duration_hours | Decimal | Suggested visit duration |
| entry_fee_adult | Decimal | Synthetic adult entry fee |
| entry_fee_child | Decimal | Synthetic child entry fee |
| opening_time | Time | Opening time |
| closing_time | Time | Closing time |
| description | Text | Attraction description |
| is_active | Boolean | Whether the attraction is supported |

### Sample Rows

| attraction_id | destination_id | attraction_name | attraction_type | visit_duration_hours | entry_fee_adult | entry_fee_child |
|---|---|---|---|---:|---:|---:|
| ATT001 | DST001 | Tea Museum | Cultural | 2 | 150 | 75 |
| ATT002 | DST001 | Mattupetty Dam | Nature | 2 | 50 | 25 |
| ATT003 | DST002 | Backwater Experience | Nature | 3 | 500 | 250 |
| ATT004 | DST003 | Baga Beach | Beach | 3 | 0 | 0 |
| ATT005 | DST004 | Botanical Garden | Nature | 2 | 100 | 50 |

All listed entry fees and operating details are synthetic test values and must not be presented as verified real-world information.

### Business Rules

- Attractions must belong to the selected destination or an explicitly planned additional destination.
- Visit duration must be positive.
- Entry fees must be non-negative.
- Activities must be scheduled within available visiting hours when those hours are known.
- Unknown entry fees must be flagged instead of assumed to be zero.
- The agent must not invent sightseeing prices.

---

## 6. Pricing Rules Dataset

**File:** `pricing_rules.csv`

**Purpose:** Stores synthetic client-specific pricing configurations.

**Primary Key:** `rule_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| rule_id | String | Unique pricing rule identifier |
| client_id | String | Travel agency identifier |
| markup_type | String | Percentage or fixed markup |
| markup_value | Decimal | Configured markup value |
| gst_percentage | Decimal | Applicable project-defined GST rate |
| gst_base | String | Amount on which GST is calculated |
| currency | String | Currency code |
| rounding_precision | Integer | Number of decimal places |
| effective_from | Date | Rule validity start date |
| effective_to | Date | Rule validity end date |
| is_active | Boolean | Whether the rule is active |

### Sample Rows

| rule_id | client_id | markup_type | markup_value | gst_percentage | gst_base | currency | rounding_precision | is_active |
|---|---|---|---:|---:|---|---|---:|---|
| PR001 | CL001 | Percentage | 10 | 5 | Subtotal + Markup | INR | 2 | True |
| PR002 | CL002 | Percentage | 12 | 5 | Subtotal + Markup | INR | 2 | True |
| PR003 | CL003 | Fixed | 2000 | 5 | Subtotal + Markup | INR | 2 | True |

### Business Rules

- Markup must follow the selected client configuration.
- GST must follow the project-defined 5% rule.
- Percentage and fixed markup must be handled separately.
- The selected pricing rule must be active and valid.
- All financial calculations must be performed using Python.
- The LLM must never independently calculate package prices.

The sample markup percentages, GST calculation base, and rounding precision are proposed synthetic configurations and require confirmation against the official project specification.

---

## 7. Quotations Dataset

**File:** `quotations.csv`

**Purpose:** Stores generated quotation details, pricing breakdowns, and human approval information.

**Primary Key:** `quote_id`

**Foreign Keys:**

- `request_id`
- `hotel_rate_id`
- `transport_rate_id`
- `rule_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| quote_id | String | Unique quotation identifier |
| request_id | String | Associated customer request |
| hotel_rate_id | String | Selected hotel rate |
| transport_rate_id | String | Selected transportation rate |
| rule_id | String | Applied pricing rule |
| room_count | Integer | Number of required hotel rooms |
| hotel_cost | Decimal | Total accommodation cost |
| transport_cost | Decimal | Total transportation cost |
| sightseeing_cost | Decimal | Total included attraction charges |
| additional_cost | Decimal | Other applicable expenses |
| subtotal | Decimal | Total cost before markup and GST |
| markup_amount | Decimal | Calculated markup |
| gst_amount | Decimal | Calculated GST |
| total_price | Decimal | Final package price |
| currency | String | Currency code |
| quote_version | Integer | Current quotation version |
| quote_status | String | Current quotation status |
| approved_by | String / Null | Authorized approver identifier |
| approved_at | DateTime / Null | Approval timestamp |
| approved_version | Integer / Null | Version approved by the human |
| pdf_path | String / Null | Generated PDF file location |
| sent_at | DateTime / Null | Quotation delivery timestamp |
| created_at | DateTime | Quotation creation timestamp |

### Sample Pricing Record

| Field | Sample Value |
|---|---|
| quote_id | QTE001 |
| request_id | REQ001 |
| hotel_rate_id | HR001 |
| transport_rate_id | TR002 |
| rule_id | PR001 |
| room_count | 2 |
| hotel_cost | 20000.00 |
| transport_cost | 19500.00 |
| sightseeing_cost | 800.00 |
| additional_cost | 0.00 |
| subtotal | 40300.00 |
| markup_amount | 4030.00 |
| gst_amount | 2216.50 |
| total_price | 46546.50 |
| currency | INR |
| quote_version | 1 |
| quote_status | Draft |
| approved_by | NULL |
| approved_at | NULL |
| approved_version | NULL |
| pdf_path | NULL |
| sent_at | NULL |

### Allowed Quotation Status Values

- Draft
- Pending Approval
- Approved
- Rejected
- Sent
- Failed

### Business Rules

- Each quotation must reference a valid customer request.
- Selected rates must be traceable to the source datasets.
- All pricing values must be generated by the Python pricing engine.
- Quotations cannot be sent without explicit human approval.
- Modified quotations must receive fresh approval.
- The approved version must match the version being delivered.
- Draft quotations must not be treated as confirmed bookings.

The initial schema supports one selected hotel rate and one selected transport rate per quotation. Multi-hotel packages and multiple rate options may require additional quotation line-item tables.

---

## 8. Itinerary Dataset

**File:** `itinerary.csv`

**Purpose:** Stores day-wise travel activities associated with generated quotations.

**Primary Key:** `itinerary_id`

**Foreign Keys:**

- `quote_id`
- `destination_id`
- `attraction_id`

### Schema

| Field | Data Type | Description |
|---|---|---|
| itinerary_id | String | Unique itinerary activity identifier |
| quote_id | String | Associated quotation identifier |
| day_number | Integer | Travel day number |
| travel_date | Date | Scheduled travel date |
| destination_id | String | Activity destination |
| attraction_id | String / Null | Associated tourist attraction |
| activity_sequence | Integer | Activity order within the day |
| activity_name | String | Scheduled activity |
| start_time | Time | Proposed activity start time |
| end_time | Time | Proposed activity end time |
| transport_required | Boolean | Whether transportation is required |
| notes | Text | Additional itinerary information |

### Sample Rows

| itinerary_id | quote_id | day_number | travel_date | destination_id | attraction_id | activity_sequence | activity_name |
|---|---|---:|---|---|---|---:|---|
| IT001 | QTE001 | 1 | 2027-01-10 | DST001 | NULL | 1 | Arrival and hotel check-in |
| IT002 | QTE001 | 2 | 2027-01-11 | DST001 | ATT001 | 1 | Tea Museum visit |
| IT003 | QTE001 | 3 | 2027-01-12 | DST001 | ATT002 | 1 | Mattupetty Dam visit |
| IT004 | QTE001 | 4 | 2027-01-13 | DST001 | NULL | 1 | Leisure and local exploration |
| IT005 | QTE001 | 5 | 2027-01-14 | DST001 | NULL | 1 | Hotel checkout and departure |

### Business Rules

- Every itinerary must reference a valid quotation.
- Day numbers must match the requested trip duration.
- Activities must follow a logical sequence.
- Activity timings must not overlap.
- Travel and accommodation arrangements must be considered.
- Sightseeing activities must reference valid attraction records when applicable.

---

## Data Relationships

The datasets are connected through primary keys and foreign keys.

| Parent Dataset | Child Dataset | Relationship | Connecting Field |
|---|---|---|---|
| destinations | trip_requests | One-to-Many | destination_id |
| destinations | hotel_rates | One-to-Many | destination_id |
| destinations | transport_rates | One-to-Many | destination_id |
| destinations | sightseeing | One-to-Many | destination_id |
| destinations | itinerary | One-to-Many | destination_id |
| trip_requests | quotations | One-to-Many | request_id |
| hotel_rates | quotations | One-to-Many | hotel_rate_id |
| transport_rates | quotations | One-to-Many | transport_rate_id |
| pricing_rules | quotations | One-to-Many | rule_id |
| quotations | itinerary | One-to-Many | quote_id |
| sightseeing | itinerary | One-to-Many | attraction_id |

### Relationship Architecture

```text
destinations
    |
    |--- trip_requests
    |         |
    |         v
    |     quotations <------ pricing_rules
    |         ^
    |         |
    |--- hotel_rates
    |         |
    |--- transport_rates
    |
    |--- sightseeing
    |         |
    |         v
    +----> itinerary <------ quotations
```

---

## Structured Agent Input

The following JSON represents a sample structured customer request.

```json
{
  "request_id": "REQ001",
  "customer_id": "CUST001",
  "destination_id": "DST001",
  "destination": "Munnar",
  "start_date": "2027-01-10",
  "end_date": "2027-01-14",
  "duration_days": 5,
  "nights": 4,
  "travellers": {
    "adults": 4,
    "children": 0
  },
  "budget": 60000,
  "currency": "INR",
  "preferences": {
    "hotel_category": "3-Star",
    "transport_type": "SUV",
    "meal_plan": "Breakfast",
    "sightseeing_required": true
  }
}
```

This structured input will be passed to the planner and relevant data retrieval tools.

---

## Deterministic Pricing Example

The following example demonstrates the expected pricing logic using synthetic dataset records.

### Customer Requirements

- Destination: Munnar
- Travellers: 4 adults
- Duration: 5 days and 4 nights
- Hotel: HR001
- Transport: TR002
- Pricing Rule: PR001
- Budget: ₹60,000

### Accommodation Cost

```text
Rooms Required = 2
Rate Per Room Per Night = ₹2,500
Number of Nights = 4

Hotel Cost = 2 × 2,500 × 4
Hotel Cost = ₹20,000
```

### Transportation Cost

```text
Vehicle Rate Per Day = ₹3,500
Driver Allowance Per Day = ₹400
Number of Days = 5

Transport Cost = (3,500 + 400) × 5
Transport Cost = ₹19,500
```

The example assumes travel remains within the included kilometre allowance.

### Sightseeing Cost

```text
Tea Museum = 4 × ₹150 = ₹600
Mattupetty Dam = 4 × ₹50 = ₹200

Sightseeing Cost = ₹800
```

### Final Package Calculation

| Pricing Component | Amount (INR) |
|---|---:|
| Accommodation | 20,000.00 |
| Transportation | 19,500.00 |
| Sightseeing | 800.00 |
| Additional Expenses | 0.00 |
| Subtotal | 40,300.00 |
| Markup (10%) | 4,030.00 |
| Amount Before GST | 44,330.00 |
| GST (5%) | 2,216.50 |
| **Final Package Price** | **46,546.50** |
| Customer Budget | 60,000.00 |
| Remaining Budget | 13,453.50 |

The quotation is within the customer's stated budget.

This example uses synthetic rates and a proposed tax calculation base. It is not an actual customer quotation or verified supplier price.

All production calculations must be performed by the `calc_package_price` Python tool using the confirmed pricing rules.

---

## Data Validation Rules

### General Validation

- Primary keys must be unique and non-null.
- Foreign keys must reference existing records.
- Mandatory fields must not be empty.
- Dates must follow the YYYY-MM-DD format.
- Currency values must follow ISO currency codes.
- Boolean values must be consistent.
- Duplicate rate records must be identified.

### Customer Request Validation

- Travel end date must not precede the start date.
- Trip duration must match the travel dates.
- Number of nights must be consistent with the accommodation plan.
- Traveller count must be greater than zero.
- Budget must be positive when provided.
- Missing mandatory information must trigger clarification.

### Rate Validation

- Hotel and transportation rates must be non-negative.
- Hotel occupancy and vehicle capacity must be positive.
- Rate validity end date must not precede its start date.
- Expired and inactive rates must be excluded.
- Unknown prices must not be replaced with zero.

### Pricing Validation

- All pricing components must use compatible currencies.
- Subtotal must equal the sum of included cost components.
- Markup must follow the configured pricing rule.
- GST must follow the project-defined tax rule.
- Monetary values should use Python Decimal for financial precision.
- Final prices must be reproducible from source data.

### Approval Validation

- Approved quotations must contain an approver identifier and approval timestamp.
- Sent quotations must have valid human approval.
- The approved quotation version must match the delivered version.
- Changes to an approved quotation must invalidate the previous approval.

---

## Synthetic Data Generation Strategy

Synthetic data will be generated using Python and Faker during the next development phase.

The generation process will:

1. Create destination master records.
2. Generate fictional hotel names and accommodation rates.
3. Generate vehicle categories and transportation rates.
4. Create sightseeing records for supported destinations.
5. Generate fictional customer travel enquiries.
6. Create client-specific pricing configurations.
7. Generate sample quotations using deterministic pricing calculations.
8. Generate related day-wise itinerary records.
9. Validate primary keys, foreign keys, data types, and business rules.
10. Export the generated datasets to CSV files.

A fixed random seed will be used to ensure reproducibility.

### Proposed Generation Tools

| Tool | Purpose |
|---|---|
| Python | Synthetic data generation |
| Faker | Fictional customer and business information |
| random | Controlled random value generation |
| datetime | Travel dates and timestamps |
| decimal | Accurate financial calculations |
| csv | CSV file generation |
| Pydantic | Structured data validation |
| Pytest | Data validation testing |

---

## Synthetic Data Testing Scenarios

The generated datasets should support both valid and invalid test cases.

| Test ID | Scenario | Expected Behaviour |
|---|---|---|
| DT001 | Complete customer request | Extract structured requirements |
| DT002 | Missing travel dates | Request clarification |
| DT003 | Hotel rate unavailable | Flag missing rate |
| DT004 | Expired hotel rate | Exclude invalid rate |
| DT005 | Vehicle capacity insufficient | Retrieve a suitable alternative |
| DT006 | Package exceeds customer budget | Flag budget mismatch |
| DT007 | Negative accommodation rate | Reject invalid data |
| DT008 | Duplicate primary key | Detect validation failure |
| DT009 | Invalid destination reference | Detect foreign key failure |
| DT010 | Quotation sent without approval | Block delivery |
| DT011 | Approved quotation modified | Require fresh approval |
| DT012 | Valid pricing inputs | Generate accurate package price |

Invalid records should be maintained as separate test fixtures rather than mixed into the clean production-like datasets.

---

## Data Privacy and Security

- All customer records must be fictional.
- Real customer phone numbers, addresses, and personal information must not be included.
- Synthetic hotel names must be distinguishable from verified supplier records.
- API keys and credentials must never be stored in datasets.
- Financial values must be clearly identified as synthetic.
- Customer information must be protected from unauthorized access.
- Generated datasets must be used only for development, demonstration, and evaluation unless replaced with authorized operational data.

---

## Agent Tool and Dataset Mapping

| Agent Tool | Required Dataset |
|---|---|
| parse_trip_request | trip_requests |
| search_hotel_rates | destinations, hotel_rates |
| search_transport_rates | destinations, transport_rates |
| Sightseeing Lookup | destinations, sightseeing |
| calc_package_price | hotel_rates, transport_rates, sightseeing, pricing_rules |
| Itinerary Planner | trip_requests, destinations, sightseeing |
| PDF Generator | quotations, itinerary, selected rate records |
| Human Approval | quotations |
| send_message | Approved quotation and authorized delivery details |

---

## Expected Outcome

The proposed data schema provides a structured foundation for the Travel Package Quote Builder Agent.

It enables the agent to retrieve relevant travel information, generate personalized itineraries, calculate accurate package prices, produce quotation PDFs, and maintain human control over quotation delivery.

The synthetic datasets will support development, testing, evaluation, and demonstration without exposing real customer information.

---

## Project Principle

**AI plans. Python calculates. Humans approve.**

---

Built as part of the **Ziro.digital 20-Day Agent Internship**.