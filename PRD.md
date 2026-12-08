# AI Travel Assistant — Product Requirements Document (PRD.md)

## Project Overview
Build a command-line conversational AI assistant that helps customers find available hotels, obtain complete price quotes, and understand cancellation policies using three supplied Python mock tools. The assistant uses LLM-driven tool selection and argument generation with a custom deterministic tool execution loop.

## Problem Statement
Customers need to search for hotels in a destination with specific dates and guest count, receive detailed price quotations including taxes and fees, and understand cancellation terms. The assistant must use the supplied tools (not direct dataset access) and handle edge cases like missing information, invalid dates, no matching options, and simulated tool failures.

## Objectives
- Enable LLM to understand natural-language hotel search requests
- Identify missing information and ask focused follow-up questions
- Select suitable tool operations and generate correct arguments
- Retrieve and communicate verified price components and cancellation terms
- Handle errors and bounded retries without inventing results
- Retain conversation context across messages
- Enforce nightly budget deterministically after availability search (room price before taxes and fees)

## User Interaction Expectations
- CLI chat interface sufficient; deployment not required
- Assistant asks follow-up questions when essential information is missing
- Assistant retains customer details (destination, dates, adults, budget) across messages
- Prices and policies grounded in tool results, not model-generated estimates
- Clear communication of budget assumption (nightly rate before taxes/fees)

## Functional Requirements
- FR1: LLM can invoke three tools: `search_availability`, `calculate_quote`, `get_cancellation_policy`
- FR2: Tool arguments generated from natural-language customer request
- FR3: Dates validated (`YYYY-MM-DD` format, within fixture range `2027-01-10` to `2027-01-31` with check-out by `2027-02-01`, check-out after check-in)
- FR4: Adult count validated (actual integer `1`-`4`; booleans rejected)
- FR5: Destination validated (non-empty string)
- FR6: Nightly budget filtering occurs in Python after `search_availability` returns raw availability results; budget is room price before taxes and fees
- FR7: Hotel/rate IDs from an appropriate successful search reused for subsequent quote/policy calls, enforced via session-scoped ID provenance
- FR8: Both quote and cancellation policy must succeed before presenting a complete verified recommendation
- FR9: Empty search results (no hotels matching criteria) and zero budget-qualified results are not treated as tool failures
- FR10: Tool errors (`ToolError` with `.code`/`.message`) converted to structured error results without exposing stack traces
- FR11: Bounded retries (maximum 2 attempts total: 1 initial attempt and 1 retry) for transient `UPSTREAM_TIMEOUT` errors (`TRAVEL_MOCK_FAIL_TOOL`); no retries for deterministic validation errors
- FR12: Conversation state retained across messages (`destination`, `check_in`, `check_out`, `adults`, `nightly_budget`)
- FR13: Availability search identity is `(destination, check_in, check_out, adults)`; changing any of those prevents reuse of stale search results, while a budget-only change reuses matching raw availability results and reapplies the new budget filter

## Non-Functional Requirements
- NF1: Python standard library only; no third-party SDKs at runtime
- NF2: All data and pricing fictional; fixture-supported date range only (10–31 Jan 2027, check-out by 1 Feb 2027)
- NF3: Inspectable JSON Lines tool execution logs (tool names, model-facing arguments, actual Python arguments, results, errors, attempt number, timestamp, duration)
- NF4: Deterministic behavior; no randomness in price/policy generation
- NF5: Bounded retries (2 attempts max for `UPSTREAM_TIMEOUT`; 0 retries for deterministic errors); endless retries or invented results prohibited
- NF6: No `.env` files, no hardcoded credentials, no API keys committed

## Scope and Exclusions
- **In Scope**: CLI chat, three tool operations, quote and policy retrieval, conversation state, post-search budget filtering, validation, ID provenance, error handling, structured tool logging
- **Out of Scope**: Hotel booking/payment functionality, web application, RAG, vector databases, multi-agent orchestration

## Five Evaluation Scenarios

### Scenario 1 — Complete Request
"Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night. Tell me the total price and whether I can cancel."
- Expected tool sequence: `search_availability` → post-search budget filter → `calculate_quote` → `get_cancellation_policy`
- Filter search results by nightly budget (`INR 6,000`/night = room price before taxes and fees)
- Present verified quote total and cancellation policy for each eligible option

### Scenario 2 — Missing Information
First message: "Find a hotel in Goa for two adults."
Second message: "12 to 14 January 2027."
- Conversation manager retains destination (`"Goa"`) and adult count (`2`) from first message
- After second message, proceeds with search using retained details

### Scenario 3 — Invalid Dates
Check-out before check-in.
- Reject before searching and provide useful explanation: "Check-out date must be after check-in date."

### Scenario 4 — No Suitable Option
Goa, 12-14 January 2027, two adults, under INR 3,000 per night.
- Successful availability search with zero budget-qualified results must not be treated as a tool failure
- Assistant communicates that matching hotels exist or were searched, but none meet the INR 3,000 per night budget

### Scenario 5 — Simulated Quote Failure
Run with: `TRAVEL_MOCK_FAIL_TOOL=calculate_quote`
- Application reports failed quotation retrieval
- Bounded retry applied (maximum 2 attempts total)
- Never invents prices
- Eventually communicates failure accurately without fabricated estimates

## Acceptance Criteria
- Correct tool selection, arguments, sequencing, and use of returned IDs (30% of evaluation)
- Accurate answers grounded in tool results, including prices and policies (25%)
- Handling clarification, invalid input, no matches, and tool failures (20%)
- Clear, maintainable code and reproducible setup (15%)
- Clear explanation of decisions, limitations, and demonstrated behavior (10%)

## Definition of Done
- [ ] CLI chat interface functional with LLM-driven tool calling (Phase 2)
- [x] Core agent engine, validation, ID provenance, budget filtering, logging, and deterministic runtime (Phase 1)
- [ ] Five demonstration scenarios saved with live LLM conversations and tool logs (Phase 2/3)
- [x] Six Phase 0 documentation files created and reconciled
- [x] Tool execution logs captured and inspectable (JSONL)
- [ ] README with setup instructions, model choice, design decisions, assumptions, limitations (Phase 3)
- [x] DECISIONS.md documenting architectural decisions
