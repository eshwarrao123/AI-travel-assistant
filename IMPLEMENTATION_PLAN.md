# AI Travel Assistant — Implementation Plan (IMPLEMENTATION_PLAN.md)

## Phase 0: Setup and Documentation ✓
### Objective
Project structure, inspect supplied files, and create engineering documentation.

### Completed
- Created and reconciled all six documentation files (`PRD.md`, `TRD.md`, `ARCHITECTURE.md`, `TOOL_FLOW.md`, `IMPLEMENTATION_PLAN.md`, `DECISIONS.md`).
- Inspected starter pack files (`ASSIGNMENT.txt`, `START_HERE.txt`, `mock_tools.py`, `hotels.json`, `example_usage.py`).

### Completion Conditions
- Phase 0 documentation reconciled and ready for Phase 1.

---

## Phase 1: Core Agent Engine & Deterministic Tool Runtime ✓
### Objective
Implement the maintainable, testable Python agent engine, validation, session provenance, post-search budget filtering, structured JSONL logging, and `unittest` test suite using standard library only (zero runtime dependencies, no live LLM provider).

### Completed Files
- `travel_assistant/__init__.py`
- `travel_assistant/llm_client.py` — provider-independent types (`ChatMessage`, `ToolCall`, `ToolResult`, `AssistantResponse`), `LLMClient` interface, and deterministic `FakeLLMClient`
- `travel_assistant/tool_schemas.py` — model-facing JSON schemas for `search_availability`, `calculate_quote`, `get_cancellation_policy`
- `travel_assistant/validation.py` — deterministic input and argument validation (including rejecting boolean guest counts)
- `travel_assistant/session.py` — `SessionState`, `SearchRecord` ID provenance, post-search budget filtering, `HotelVerificationRecord` tracking
- `travel_assistant/tool_executor.py` — controlled dispatcher, argument separation, provenance/budget checks, max-2-attempt `UPSTREAM_TIMEOUT` retry, structured error conversion
- `travel_assistant/logging_config.py` — configurable JSON Lines tool execution logger
- `travel_assistant/output.py` — verified-results formatter with `Asia/Kolkata` timezone handling
- `travel_assistant/agent.py` — bounded tool-calling loop coordinating `SessionState`, `LLMClient`, and `ToolExecutor`
- `app.py` — basic CLI integration entry point (no live LLM provider connected; `--demo` uses `FakeLLMClient`)
- `tests/__init__.py`, `tests/test_validation.py`, `tests/test_tool_executor.py`, `tests/test_session.py`, `tests/test_agent.py`, `tests/test_budget_filtering.py`, `tests/test_logging_and_cli.py`
- `artifacts/conversations/` and `artifacts/tool_logs/`

### Phase 1.6 Critical & Reliability Repairs ✓
- Fixed `TravelAgent.run_turn()` tool-call/result pairing on `max_tool_calls` limits (`TOOL_CALL_LIMIT_REACHED` structured results for skipped calls, `call_id` normalization, defensive `get_tool_schemas()` copy per round).
- Fixed stale `nightly_budget_inr` inheritance on unbudgeted `search_availability` calls and implemented budget-only cached raw-result reuse (`execution_mode="cache_reuse"` in JSONL logs).
- Fixed single-date ISO validation in `SessionState.update_preferences()` and added regression coverage (`47` tests total).

### Phase 1.8 Final Protocol Identity & Demo Log Isolation ✓
- Added session-unique internal `call_id` registration (`SessionState.register_tool_call_id()`, `tool_call_id_map`) and `original_call_id` metadata on `ToolCall` / `ToolResult`.
- Isolated `python app.py --demo` JSONL logs with unique per-run filenames by default plus explicit `--log-file` / `--overwrite-log` support (`ToolExecutionLogger(..., overwrite=...)`).

### Completion Conditions Verified
- `python -m unittest discover -s tests -v` passes with isolated temporary log directories
- `python example_usage.py` continues to pass unchanged
- Starter files (`ASSIGNMENT.txt`, `START_HERE.txt`, `mock_tools.py`, `hotels.json`, `example_usage.py`) remain unmodified
- Zero third-party runtime dependencies, zero live LLM SDKs, zero credentials, zero `.env` files

---

## Phase 2A: Gemini 4 Hydrogen Interactions API Integration ✓
### Objective
Integrate Google Gemini Developer API (`gemini-4-hydrogen`) via the official `google-genai` Interactions API without automatic SDK tool execution, keeping the core agent provider-independent.

### Completed Files
- `travel_assistant/gemini_client.py` — `GeminiInteractionsClient` (`gemini-4-hydrogen`, `thinking_level="medium"`, `store=True`, per-session `previous_interaction_id` and message-delta tracking, schema sanitization, typed error mapping)
- `travel_assistant/llm_client.py` & `travel_assistant/agent.py` — optional `session_id` parameter on `LLMClient.generate()` and single shared `prompts/system_prompt.md` loader
- `prompts/system_prompt.md` — runtime assistant instructions
- `app.py` — default interactive CLI wired to `GeminiInteractionsClient.from_env()` (`--demo` retained offline with `FakeLLMClient`)
- `requirements.txt` (`google-genai==3.9.0`, minimum `2.34.0`) & `README.md`
- `tests/test_gemini_client.py` — mocked SDK unit tests covering schema conversion, stateful continuations, deltas, multi-session isolation, errors, and no-leakage guarantees

### Completion Conditions
- All unit tests pass offline with mocked SDK responses (`python -m unittest discover -s tests -v`)
- Missing `GEMINI_API_KEY` exits cleanly with setup instructions
- Phase 2A.2 / 2A.3 added centralized `.env` loading (`python-dotenv`, `override=False`), `GEMINI_MODEL` selection, `HttpOptions` millisecond timeout fix (`60000` ms), and `_interactions_errors` exception mapping

---

## Phase 2B: Groq Runtime Adapter & Live Hotel Integration ✓
### Objective
Integrate Groq (`openai/gpt-oss-120b` via `groq==1.7.0` Chat Completions) as the active runtime provider while retaining Gemini (`GeminiInteractionsClient`) as an optional alternative and `FakeLLMClient` for offline demos/tests.

### Completed Files
- `travel_assistant/groq_client.py` — `GroqChatClient` (`openai/gpt-oss-120b`, full normalized history mapping, `to_groq_tool_declarations()`, `parallel_tool_calls=False`, `max_retries=0` SDK config with bounded `429`/`5xx` retries, typed `GroqProviderError` hierarchy)
- `travel_assistant/llm_client.py` & `travel_assistant/__init__.py` — shared `ProviderError` / `ProviderConfigurationError` base classes and Groq exports
- `app.py` — `AI_PROVIDER` provider selection (`groq` default, `gemini` alternative) with unified error handling and preserved `--demo` mode
- `requirements.txt`, `.env.example`, `README.md`, `TRD.md`, `ARCHITECTURE.md`, `TOOL_FLOW.md`, `DECISIONS.md`
- `tests/test_groq_client.py`, `tests/test_env_configuration.py`, `tests/test_logging_and_cli.py`

### Completion Conditions
- All unit tests pass offline (`python -m unittest discover -s tests -v`)
- Live Groq text smoke test (`GROQ_ADAPTER_OK`) and live Scenario 1 tool-calling flow verified through `TravelAgent` + `ToolExecutor`

---

## Phase 3: Demonstration Scenarios and Submission (Future)
### Objective
Run and save conversations + JSONL tool logs for all five evaluation scenarios, write `README.md`, and package the submission.
