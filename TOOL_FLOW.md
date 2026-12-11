# AI Travel Assistant — Tool Flow Documentation (TOOL_FLOW.md)

## Complete Multi-Tool Execution Sequence for Scenario 1

### Scenario 1: Complete Request
**"Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night. Tell me the total price and whether I can cancel."**

### Expected Tool Sequence

#### Step 1: `search_availability`
- **Model-facing call**: `search_availability(destination="Goa", check_in="2027-01-12", check_out="2027-01-14", adults=2, max_nightly_budget_inr=6000)`
- **Argument separation**:
  - Actual Python args passed to `mock_tools.search_availability`: `destination="Goa"`, `check_in="2027-01-12"`, `check_out="2027-01-14"`, `adults=2`
  - Assistant-side constraint: `max_nightly_budget_inr=6000` (NOT passed to `mock_tools.search_availability`)
- **Python execution**: Validate destination, dates, adults; invoke `mock_tools.search_availability`; return 3 raw results: Palm Grove Stay (`GOA-101` / `GOA-101-FLEX`, 4500/night), Seabreeze Retreat (`GOA-102` / `GOA-102-FLEX`, 6200/night), Old Quarter Rooms (`GOA-103` / `GOA-103-SAVER`, 3800/night).
- **Provenance & logging**: Raw results logged to JSONL before filtering and recorded in session-scoped `SearchRecord` under search identity `("goa", "2027-01-12", "2027-01-14", 2)`.

#### Step 2: Filter by Budget (Python deterministic post-search enforcement)
- **Budget**: INR 6,000 per night (nightly room rate before taxes and fees)
- **Palm Grove Stay**: `nightly_rate_inr = 4500 <= 6000` (eligible)
- **Seabreeze Retreat**: `nightly_rate_inr = 6200 > 6000` (over budget; excluded from quote/policy calls)
- **Old Quarter Rooms**: `nightly_rate_inr = 3800 <= 6000` (eligible)
- **Budget-qualified candidates**: 2 options (`GOA-101`, `GOA-103`)

#### Step 3: `calculate_quote` for Palm Grove Stay
- **LLM call**: `calculate_quote(hotel_id="GOA-101", rate_id="GOA-101-FLEX", check_in="2027-01-12", check_out="2027-01-14", adults=2)`
- **Python execution**: Validate arguments + session ID provenance + budget eligibility; call `mock_tools.calculate_quote`; returns `room_subtotal_inr = 9000`, `tax_inr = 1080`, `booking_fee_inr = 200`, `total_inr = 10280`.

#### Step 4: `get_cancellation_policy` for Palm Grove Stay
- **LLM call**: `get_cancellation_policy(hotel_id="GOA-101", rate_id="GOA-101-FLEX", check_in="2027-01-12")`
- **Python execution**: Validate arguments + session ID provenance + budget eligibility; call `mock_tools.get_cancellation_policy`; returns `timezone="Asia/Kolkata"`, `free_cancellation_deadline="2027-01-09T18:00:00+05:30"`.

#### Step 5: `calculate_quote` for Old Quarter Rooms
- **LLM call**: `calculate_quote(hotel_id="GOA-103", rate_id="GOA-103-SAVER", check_in="2027-01-12", check_out="2027-01-14", adults=2)`
- **Result**: `total_inr = 8712` (`7600` subtotal + `912` tax + `200` booking fee).

#### Step 6: `get_cancellation_policy` for Old Quarter Rooms
- **LLM call**: `get_cancellation_policy(hotel_id="GOA-103", rate_id="GOA-103-SAVER", check_in="2027-01-12")`
- **Result**: `free_cancellation_deadline = null` (non-refundable).

#### Step 7: Present Verified Results
- Both options have quote AND cancellation policy succeeded and are marked verified.
- Present nightly rate, nights, subtotal, tax, booking fee, total, and cancellation terms in `Asia/Kolkata` timezone, stating that the nightly budget refers to the room rate before taxes and fees.

### Identifier Preservation, Provenance, and State Updates
- `hotel_id` and `rate_id` returned by `search_availability` are stored in session-scoped `SearchRecord` entries bound to `(destination, check_in, check_out, adults)`.
- Subsequent `calculate_quote` and `get_cancellation_policy` calls must reference an ID pair from a matching `SearchRecord` (and must meet the active budget constraint).
- **Provider ID & conversation-history mapping**:
  - **Groq (`travel_assistant/groq_client.py`, active default)**: Chat Completions is stateless on the server, so `GroqChatClient` sends the full normalized history (`system`, `user`, `assistant` with `tool_calls`, and `tool` with `tool_call_id=original_call_id`, `name`, and serialized JSON `content`) on every request. Because `openai/gpt-oss-120b` does not support parallel tool calling, `parallel_tool_calls=False` is set and `TravelAgent` runs calls sequentially.
  - **Gemini (`travel_assistant/gemini_client.py`, optional alternative)**: Gemini `function_call` steps provide server-assigned `step.id`s preserved as `original_call_id` on `ToolCall` / `ToolResult`. Stateful turns chain via `previous_interaction_id` (`store=True`, `thinking_level="medium"`), sending only unsent `user_input` or `function_result` (`call_id=original_call_id`) deltas without duplicating server-stored assistant/thought steps.
- **Budget-only change**: Matching raw availability results are reused without re-calling `mock_tools.search_availability()`, the new budget filter is reapplied, and the log records `execution_mode="cache_reuse"` (`attempt=0`, `reused_search_id`).
- **Unbudgeted search after budgeted search**: Omitting `max_nightly_budget_inr` on a `search_availability` call sets the search's active budget to `None` rather than inheriting an earlier search's budget.
- **Destination, date, or adult count change**: Stale search results from the prior criteria cannot be reused; a fresh `search_availability` call is executed (`execution_mode="tool_invocation"`).

---

## Tool 1: `search_availability`
- **Model-facing parameters**: `destination` (str, required), `check_in` (str `YYYY-MM-DD`, required), `check_out` (str `YYYY-MM-DD`, required), `adults` (int 1–4, required), `max_nightly_budget_inr` (number/int > 0, optional assistant-side constraint).
- **Python function signature**: `search_availability(destination, check_in, check_out, adults)` (unmodified).
- **Validation**: Non-empty `destination`, valid ISO calendar dates, `check_out > check_in`, stay in `2027-01-10`..`2027-01-31` (check-out `<= 2027-02-01`), `type(adults) is int` and `1 <= adults <= 4`, valid positive `max_nightly_budget_inr` if provided.
- **Retry**: Max 2 attempts on `UPSTREAM_TIMEOUT`; 0 retries on deterministic validation errors.

## Tool 2: `calculate_quote`
- **Model-facing & Python parameters**: `hotel_id` (str), `rate_id` (str), `check_in` (str `YYYY-MM-DD`), `check_out` (str `YYYY-MM-DD`), `adults` (int 1–4).
- **Validation**: All argument validations + session-scoped provenance check (pair exists in matching successful search for the stay and meets active budget).
- **Retry**: Max 2 attempts on `UPSTREAM_TIMEOUT`; 0 retries on deterministic validation/provenance/availability errors.

## Tool 3: `get_cancellation_policy`
- **Model-facing & Python parameters**: `hotel_id` (str), `rate_id` (str), `check_in` (str `YYYY-MM-DD`).
- **Validation**: `hotel_id`/`rate_id` non-empty, valid `check_in` within `2027-01-10`..`2027-01-31`, session-scoped provenance check (pair exists in matching successful search for that `check_in` and meets active budget).
- **Retry**: Max 2 attempts on `UPSTREAM_TIMEOUT`; 0 retries on deterministic validation/provenance errors.
