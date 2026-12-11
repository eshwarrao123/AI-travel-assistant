# AI Travel Assistant

A deterministic, tool-using hotel search assistant in Python built around a custom bounded agent loop with **Groq (`openai/gpt-oss-120b`)** as the active runtime provider and **Google Gemini (`gemini-4-hydrogen`)** as an optional alternative provider.

## Overview & Architecture

The assistant helps customers search available single-room hotel stays, obtain authoritative full price quotes (room subtotal, taxes, booking fees, total in INR), and inspect cancellation policies (`Asia/Kolkata` timezone) strictly through the three supplied mock tools—never by reading `hotels.json` directly or inventing figures.

```text
app.py (CLI + .env loader + provider selection)
  └── TravelAgent (agent.py: bounded loop, max_tool_rounds=8, max_tool_calls=12)
        ├── LLMClient (llm_client.py)
        │     ├── GroqChatClient (groq_client.py — active default: openai/gpt-oss-120b)
        │     ├── GeminiInteractionsClient (gemini_client.py — optional: gemini-4-hydrogen)
        │     └── FakeLLMClient (offline demo & unit tests)
        ├── SessionState (session.py — stay preferences, ID provenance, budget filter, call-ID map)
        └── ToolExecutor (tool_executor.py)
              ├── Validation (validation.py — dates, adults, budget, IDs)
              ├── Supplied Mock Tools (mock_tools.py -> hotels.json)
              └── ToolExecutionLogger (logging_config.py -> artifacts/tool_logs/*.jsonl)
```

For deeper documentation, see [ARCHITECTURE.md](ARCHITECTURE.md), [TRD.md](TRD.md), [TOOL_FLOW.md](TOOL_FLOW.md), and [DECISIONS.md](DECISIONS.md).

## Project Structure

- `app.py` — Interactive CLI entry point (`AI_PROVIDER=groq` default, `AI_PROVIDER=gemini` optional, `--demo` offline mode)
- `scripts/run_scenarios.py` — Minimal Phase 3 live scenario runner capturing paired conversation JSON and JSONL tool logs
- `prompts/system_prompt.md` — Single runtime system prompt loaded by `AgentConfig` and `app.py`
- `travel_assistant/` — Core package (`agent.py`, `llm_client.py`, `groq_client.py`, `gemini_client.py`, `tool_schemas.py`, `tool_executor.py`, `validation.py`, `session.py`, `output.py`, `logging_config.py`)
- `mock_tools.py`, `hotels.json`, `example_usage.py` — Supplied fictional hotel tools and fixture dataset (unmodified)
- `tests/` — Standard-library `unittest` suite (73 offline tests using mocked SDK responses)
- `artifacts/conversations/` & `artifacts/tool_logs/` — Saved live scenario transcripts (`.json`) and structured tool execution logs (`.jsonl`)

## Setup (Python 3.11+ / Tested on 3.12.10)

Install the runtime dependencies (`groq`, `google-genai`, and `python-dotenv`):

```bash
pip install -r requirements.txt
```

Tested with:
- **Python:** `3.12.10` (compatible with Python `3.11+`)
- **Groq SDK:** `groq==1.7.0`
- **Google GenAI SDK:** `google-genai==3.9.0` (optional alternative; minimum `2.34.0` for Interactions API)
- **Dotenv:** `python-dotenv>=1.0.0,<2.0.0`

## Environment & Provider Configuration (`.env`)

Live interactive mode selects the provider via `AI_PROVIDER` (defaults to `groq`):
- **`AI_PROVIDER=groq`** (active default): uses `GROQ_API_KEY` and `GROQ_MODEL` (defaults to `openai/gpt-oss-120b`).
- **`AI_PROVIDER=gemini`** (optional alternative): uses `GEMINI_API_KEY` and `GEMINI_MODEL` (defaults to `gemini-4-hydrogen`).

### Creating `.env` locally

1. Copy `.env.example` to `.env` in the project root:
   - **PowerShell**: `Copy-Item .env.example .env`
   - **POSIX / bash**: `cp .env.example .env`
2. Edit `.env` with your API key (never commit `.env`):
   ```dotenv
   AI_PROVIDER=groq
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```
   To run with Gemini instead, set `AI_PROVIDER=gemini` and configure `GEMINI_API_KEY` / `GEMINI_MODEL`.
3. `app.py` invokes `load_dotenv(override=False)` once before creating the live client, so variables already set in your OS shell take precedence over `.env`. `.gitignore` ignores `.env` and `.env.*` while keeping `.env.example`.

## Running the CLI & Offline Tests

- **Interactive live CLI** (uses `.env` or shell env; Groq default):
  ```bash
  python app.py
  ```
- **Offline scripted demonstration** (`FakeLLMClient`, no API key required):
  ```bash
  python app.py --demo
  ```
  Optional flags: `--log-file <path>` and `--overwrite-log`.
- **Original starter tool demonstration**:
  ```bash
  python example_usage.py
  ```
- **Automated offline unit & integration tests** (73 tests, no API key or network required):
  ```bash
  python -m unittest discover -s tests -v
  ```

## How Tool Calling Works

1. **Allowlisted schemas only**: Only `search_availability`, `calculate_quote`, and `get_cancellation_policy` are exposed (`tool_schemas.py`). Hosted provider tools (`browser_search`, `code_execution`, Google Search, Maps) are never enabled.
2. **Client-side sequential execution**: `GroqChatClient` sets `parallel_tool_calls=False` (`openai/gpt-oss-120b` does not support parallel tool calls) and sends the full normalized conversation history (`system`, `user`, `assistant` with `tool_calls`, and `tool` with `tool_call_id`, `name`, and JSON `content`) on every request. `TravelAgent` assigns session-unique internal IDs while preserving `original_call_id` for provider correlation.
3. **Deterministic validation & budget separation**: Before invoking the LLM, `TravelAgent` deterministically pre-validates any unambiguous explicit stay date pair (`YYYY-MM-DD`, full natural-language dates, or compact same-month ranges) against `validation.validate_stay_dates()` (`INVALID_DATE`, `INVALID_STAY`, `OUTSIDE_FIXTURE`). `ToolExecutor` also validates destination, dates, stay order, fixture range, and integer guest count (`1`–`4`, rejecting booleans) **before** invoking `mock_tools`. `max_nightly_budget_inr` is stripped before calling `mock_tools.search_availability()` and applied in Python against `nightly_rate_inr` after raw results return.
4. **Session-scoped ID provenance**: `calculate_quote` and `get_cancellation_policy` require `(hotel_id, rate_id)` pairs originating from an active matching `SearchRecord` that meets the active nightly budget.
5. **Bounded retries**: `ToolExecutor` retries `UPSTREAM_TIMEOUT` (`TRAVEL_MOCK_FAIL_TOOL`) at most once (`2` attempts total) and performs `0` retries on deterministic validation/provenance errors. Both `calculate_quote` and `get_cancellation_policy` must succeed before a candidate is marked verified.

## Reproducing the Five Evaluation Scenarios

To re-run all five live scenarios against Groq (`openai/gpt-oss-120b`) and regenerate the paired artifacts:

```bash
python scripts/run_scenarios.py --pause-seconds 35
```

Or run individual scenarios (e.g., Scenario 5 sets `TRAVEL_MOCK_FAIL_TOOL=calculate_quote` temporarily in a `try/finally` block and restores the environment afterward):

```bash
python scripts/run_scenarios.py --scenarios 5 --pause-seconds 0
```

Saved Phase 3 evidence artifacts:
- Conversations (`artifacts/conversations/`):
  - `scenario_01_complete_goa.json`
  - `scenario_02_missing_dates.json`
  - `scenario_03_invalid_dates.json`
  - `scenario_04_no_budget_match.json`
  - `scenario_05_quote_timeout.json`
- Tool logs (`artifacts/tool_logs/`):
  - `scenario_01_complete_goa.jsonl`
  - `scenario_02_missing_dates.jsonl`
  - `scenario_03_invalid_dates.jsonl`
  - `scenario_04_no_budget_match.jsonl`
  - `scenario_05_quote_timeout.jsonl`

## Key Design Decisions, Assumptions & Limitations

- **Custom bounded agent loop** over external agent frameworks for full transparency, deterministic validation, and zero-dependency offline testing.
- **Provider-independent `LLMClient` abstraction** supporting both stateless-request Chat Completions (`GroqChatClient`, sending full history) and stateful `previous_interaction_id` Interactions (`GeminiInteractionsClient`, sending message deltas).
- **Explicit retry coordination**: `GroqChatClient` disables hidden SDK retries (`max_retries=0`) and applies bounded retries only for HTTP `429` (honoring `Retry-After` up to 60s) and transient `5xx` (excluding `504`), never retrying ambiguous timeouts.
- **Scope & assumptions**: Single room, `1`–`4` adult guests, INR currency, fictional fixture stays within `2027-01-10` to `2027-01-31` (check-out by `2027-02-01`), nightly budget evaluated before taxes and fees, information only (no booking or payments).
- **Known limitations**:
  - `openai/gpt-oss-120b` on Groq does not support parallel tool calls, requiring sequential tool rounds (`~6` rounds for multi-hotel quote + policy retrieval).
  - Groq free-tier TPM limits (~8,000 TPM on `openai/gpt-oss-120b`) can throttle rapid multi-round bursts, mitigated via `Retry-After` backoff and inter-scenario pacing.
  - Python's `validation.py` deterministically rejects unambiguous invalid stay dates (such as check-out before check-in in Scenario 3) before calling the LLM (`0` tool invocations), while ambiguous date phrasing still flows through the LLM and `ToolExecutor` validation.
  - Gemini (`AI_PROVIDER=gemini`) remains available as an optional alternative, though live `generativelanguage.googleapis.com` calls timed out at 60s from the test host during Phase 2A.3.

## Time Spent

- **Developer confirmation required:** `[TODO: enter actual active hours spent before final submission]` *(Repository file timestamps span multi-phase work across 2026-12-08 to 2026-12-11; active engineering hours are not automatically tracked.)*

## AI Tools Used

See [AI_TOOL_USAGE.md](AI_TOOL_USAGE.md) for the full disclosure of AI coding tools (ChatGPT, Cline/Nemotron, Antigravity/Gemini) and external documentation references used in this project.
