# AI Travel Assistant — Technical Requirements Document (TRD.md)

## Python Runtime Requirements
- Python 3.11+ compatible (verified on Python 3.12.10)
- Core deterministic runtime and mock tools use Python standard library only
- Phase 2B active runtime LLM integration uses the official `groq` Python SDK (`groq==1.7.0` tested) with `python-dotenv>=1.0.0,<2.0.0`; optional Gemini alternative uses `google-genai==3.9.0` (minimum `2.34.0` for Interactions API), all listed in `requirements.txt`
- `TRAVEL_MOCK_FAIL_TOOL` environment variable for simulating `UPSTREAM_TIMEOUT` failures during testing/development
- `AI_PROVIDER` (`groq` default, or `gemini`), `GROQ_API_KEY` (and optional `GROQ_MODEL`, defaulting to `openai/gpt-oss-120b`), or `GEMINI_API_KEY` (and optional `GEMINI_MODEL`, defaulting to `gemini-4-hydrogen`) required at runtime for live `python app.py` mode via process environment or project-local `.env` loaded by `app.load_local_env()` with `override=False` (never required for `--demo` or unit tests)

## Supplied Tool Contracts

### 1. `search_availability(destination, check_in, check_out, adults)`
- **Inputs**: `destination` (str), `check_in` (`YYYY-MM-DD` str), `check_out` (`YYYY-MM-DD` str), `adults` (int 1–4)
- **Output**: `currency="INR"`, `check_in`, `check_out`, `adults`, `results` list with `hotel_id`, `rate_id`, `name`, `destination`, `nightly_rate_inr`, `max_adults`
- **Python validates**: date format, stay within fixture (`2027-01-10` to `2027-01-31`, check-out by `2027-02-01`), `adults` type (`type(adults) is not int`) and range `1`–`4`, non-empty `destination`
- **Destination matching**: case-insensitive, ignores surrounding spaces
- **Empty results**: returns `results: []` for unknown or unavailable criteria (not an error)
- **Note**: Does NOT accept a budget parameter; budget filtering occurs in the assistant layer after search

### 2. `calculate_quote(hotel_id, rate_id, check_in, check_out, adults)`
- **Inputs**: `hotel_id` (str), `rate_id` (str), `check_in` (`YYYY-MM-DD` str), `check_out` (`YYYY-MM-DD` str), `adults` (int 1–4)
- **Output**: `hotel_id`, `rate_id`, `hotel_name`, `currency="INR"`, `check_in`, `check_out`, `adults`, `rooms=1`, `nights`, `nightly_rate_inr`, `room_subtotal_inr`, `tax_inr`, `booking_fee_inr=200`, `total_inr`
- **Tax**: `subtotal * 12 // 100` (integer arithmetic, exact for multiples of 100)
- **Python validates**: `hotel_id`/`rate_id` via `_hotel_rate`, availability recheck via `_available`, date format, stay validity, `adults` type and range

### 3. `get_cancellation_policy(hotel_id, rate_id, check_in)`
- **Inputs**: `hotel_id` (str), `rate_id` (str), `check_in` (`YYYY-MM-DD` str)
- **Output**: `hotel_id`, `rate_id`, `check_in`, `timezone="Asia/Kolkata"`, `free_cancellation_deadline` (str or `null`, format `YYYY-MM-DDTHH:MM:SS+05:30`), `policy` (str)
- **Python validates**: `hotel_id`/`rate_id` provenance, `check_in` date within fixture (`2027-01-10` to `2027-01-31`)

## Tool Execution & Validation Rules
- Only 3 supported tool names: `search_availability`, `calculate_quote`, `get_cancellation_policy`; any other name is rejected before dispatch
- Model-facing `search_availability` schema may include optional `max_nightly_budget_inr` as an assistant-side constraint; the executor strips it and passes only `(destination, check_in, check_out, adults)` to `mock_tools.search_availability`
- Input validation (before dispatch):
  - `destination`: non-empty string
  - `check_in` / `check_out`: strict `YYYY-MM-DD` valid calendar date, `check_out > check_in`, stay within `2027-01-10`..`2027-01-31` (check-out `<= 2027-02-01`)
  - `adults`: `type(adults) is int` and `1 <= adults <= 4` (booleans rejected)
  - `hotel_id`, `rate_id`: non-empty strings
  - `max_nightly_budget_inr` (when provided): positive integer or finite positive number (`not isinstance(val, bool)`)
- Session-scoped ID provenance:
  - Successful `search_availability` calls record `(search_id, destination, check_in, check_out, adults, returned hotel/rate pairs, raw results)`
  - Subsequent `calculate_quote` or `get_cancellation_policy` calls must reference a `(hotel_id, rate_id)` pair from a matching successful search (same destination/stay/adults criteria) and must be budget-qualified when a nightly budget is active
  - Stale results from earlier incompatible searches cannot be reused

## Budget Filtering & Verified Results
- Budget filtering occurs deterministically in Python after `search_availability` returns raw results
- Compares `nightly_rate_inr <= max_nightly_budget_inr` (room rate before taxes/fees), never `total_inr`
- Raw availability results are preserved separately from budget-filtered candidates so the model and user can distinguish "no hotels available" from "hotels available, none within budget"
- Verified results record tracks each candidate's quote and cancellation policy independently; only candidates with both a successful quote and a successful cancellation policy (and budget qualification when a budget applies) are marked verified

## Conversation State Requirements
- Essential customer details retained in session: `destination`, `check_in`, `check_out`, `adults`, `nightly_budget_inr`
- Search identity is `(destination, check_in, check_out, adults)`
- Individual date updates (`check_in` or `check_out` via `update_preferences`) validate strict ISO `YYYY-MM-DD` calendar format immediately; full stay ordering and fixture-range checks run once both dates are present
- When recording a new `search_availability` result, `nightly_budget_inr` is set to the exact constraint supplied for that search (`None` if omitted, preventing stale budget leakage from prior searches)
- When any search identity field changes (`destination`, `check_in`, `check_out`, or `adults`), stale search results and verified recommendations from the prior search are not reused for new queries
- A budget-only change on the active search identity reuses the matching raw availability results without re-invoking `mock_tools.search_availability()`, reapplies the budget filter, and logs `execution_mode="cache_reuse"`

## Retry Policy & Error Handling
- `ToolError` exposes `.code` and `.message`, converted into structured error results (never exposing internal stack traces)
- **Transient errors (`UPSTREAM_TIMEOUT`)**: maximum **2 attempts total** (1 initial attempt + 1 retry)
- **Deterministic errors** (`INVALID_DESTINATION`, `INVALID_DATE`, `INVALID_STAY`, `OUTSIDE_FIXTURE`, `INVALID_GUESTS`, `UNKNOWN_HOTEL`, `UNKNOWN_RATE`, `NOT_AVAILABLE`, `UNKNOWN_TOOL`, `INVALID_ARGUMENTS`, `PROVENANCE_ERROR`, `BUDGET_INELIGIBLE`, `TOOL_CALL_LIMIT_REACHED`): **0 retries** (fail on first attempt)
- Complete agent execution loop is bounded by a configurable `max_tool_rounds` / `max_tool_calls` limit; every `tool_call` in an assistant batch (including skipped calls when `max_tool_calls` is reached) receives a paired `role="tool"` result message in `session.messages`, and missing/duplicate `call_id`s are assigned session-unique internal IDs via `SessionState.register_tool_call_id()` while preserving `original_call_id` metadata on `ToolCall`, `ToolResult`, and `session.tool_call_id_map`
- Empty search results (`results: []`) and zero budget-qualified options are not errors

## Logging Requirements
- JSON Lines (`.jsonl`) execution logs with configurable output directory/path (`log_dir` / `log_file`) and safe default append mode (`overwrite=False`, with explicit opt-in `overwrite=True` when a single-run scenario file is intentionally regenerated)
- `python app.py --demo` creates a unique timestamped+suffixed per-run log file under `artifacts/tool_logs/` by default (preventing cross-run mixing or overwriting), and supports `--log-file <path>` (plus optional `--overwrite-log`) for Phase 3 scenario capture
- Each record logs: `session_id`, `tool_name`, `execution_mode` (`"tool_invocation"` or `"cache_reuse"`), optional `reused_search_id`, `model_arguments`, `tool_arguments`, `assistant_constraints`, `attempt` (`0` for cache reuse, `1..2` for invocations), `timestamp`, `status` (`"success"` or `"error"`), `result` (raw tool output before budget filtering) or `error` (`code` + `message`), and `duration_ms`
- Never log API keys or credentials (secret-like keys redacted)

## Runtime LLM Integration & Security Considerations
- **Active runtime provider (Groq)**: `travel_assistant/groq_client.py` -> `GroqChatClient` (`openai/gpt-oss-120b` default, configurable via `GROQ_MODEL`, `groq==1.7.0` Chat Completions API, `temperature=0.0`, `parallel_tool_calls=False`, `max_retries=0` on SDK client, `timeout=60.0`)
- **Alternative provider (Gemini)**: `travel_assistant/gemini_client.py` -> `GeminiInteractionsClient` (`gemini-4-hydrogen` default, configurable via `GEMINI_MODEL`, `google-genai==3.9.0` stateful Interactions API, `thinking_level="medium"`, `store=True`, `previous_interaction_id`, `types.HttpOptions(timeout=60000)` ms and `interactions.create(timeout=60.0)` s)
- **Conversation-history difference**: `GroqChatClient` sends the full normalized conversation history (`system`, `user`, `assistant` with `tool_calls`, `tool` with `tool_call_id` + `name` + JSON `content`) on every request without `previous_interaction_id` or delta state; `GeminiInteractionsClient` sends only unsent deltas chained by `previous_interaction_id`. Session isolation across concurrent `SessionState` instances holds for both.
- **Sequential tool calling**: `openai/gpt-oss-120b` does not support parallel tool calling (`parallel_tool_calls=False`). If any unexpected batch of tool calls arrives, `TravelAgent.run_turn()` executes them sequentially and pairs every `tool_call` with a `role="tool"` result.
- **Provider exception handling**: Unified `ProviderError` / `ProviderConfigurationError` hierarchy (`GroqProviderError` and `GeminiProviderError`). Both adapters disable conflicting blind retries on timeouts/connections (`APITimeoutError`, `APIConnectionError`, `504` -> `retryable=False`) and authentication/invalid-request errors (`400`/`401`/`403`/`404`/`422`), allowing bounded 2-attempt retries only for `429` (with bounded `Retry-After` support in `GroqChatClient`) and transient `5xx` (excluding `504`).
- **Native tool execution**: Client-side only; no automatic SDK execution and no Groq built-in tools (`browser_search`, `code_interpreter`) or Gemini Search/Maps/Computer Use tools enabled
- **Credentials & security**: `GROQ_API_KEY` / `GEMINI_API_KEY` read strictly from `os.environ` (populated optionally from ignored project-local `.env` via `app.load_local_env()` with `override=False`); `.env` is ignored by `.gitignore` and never committed, printed, or logged; no credentials sent to `FakeLLMClient`
- **Known limitations**: Live authenticated calls require a developer-supplied `GEMINI_API_KEY` and network access; explicit `cachedContents` caching is not supported on `gemini-4-hydrogen`
- **No direct LLM access to `hotels.json`**: All hotel data flows through `ToolExecutor` -> `mock_tools.py`
- **Development tools**: AI coding tools and skills (`ponytail`, `gemini-api-dev`) are excluded from git via `.gitignore` and disclosed separately from temporary helper scripts, which are not AI coding tools
