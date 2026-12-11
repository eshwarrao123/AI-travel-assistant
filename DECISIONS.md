# AI Travel Assistant — Decisions Document (DECISIONS.md)

## Confirmed Architectural Decisions

### 1. Custom Direct Function-Calling Loop (vs LangChain/LangGraph)
- **Decision**: Implement a custom bounded tool-calling loop rather than LangChain, LangGraph, or other agent frameworks.
- **Reason**: Small scope (3 tools, fixed fixture); custom loop is transparent, stdlib-only, and directly testable.
- **Status**: Confirmed

### 2. Python Standard Library Core + Minimal Live SDK Dependencies
- **Decision**: Keep the core engine, validation, session provenance, logging, and mock tools pure Python 3.11+ standard library, and include only `groq==1.7.0` (active runtime provider), `google-genai==3.9.0` (optional Gemini alternative), and `python-dotenv>=1.0.0,<2.0.0` in `requirements.txt` (no LangChain/LangGraph).
- **Reason**: Preserves zero-dependency offline execution (`--demo` and unit tests) while supporting both Groq Chat Completions and Gemini Interactions API in live mode.
- **Status**: Confirmed & Updated (Phase 2B)

### 3. Three Supported Tool Names Only
- **Decision**: Execution layer accepts only `search_availability`, `calculate_quote`, and `get_cancellation_policy`.
- **Reason**: Enforces assignment scope and prevents unknown/arbitrary tool invocation.
- **Status**: Confirmed

### 4. Post-Search Nightly Budget Filtering (Before Taxes and Fees)
- **Decision**: `mock_tools.search_availability()` does not accept a budget parameter. The model-facing `search_availability` schema may accept an optional `max_nightly_budget_inr` assistant-side constraint, which is stripped before calling `mock_tools.search_availability()`. Python then filters raw results by `nightly_rate_inr <= max_nightly_budget_inr` while preserving raw availability results separately.
- **Reason**: Complies with the unmodified starter signature, enforces budget deterministically, and allows clear explanation when hotels exist but none meet the budget.
- **Status**: Confirmed

### 5. Availability Search Identity & Session-Scoped ID Provenance
- **Decision**: Availability search identity is `(destination, check_in, check_out, adults)`. Budget is a separate filtering constraint explicitly scoped to each search (omitted `max_nightly_budget_inr` means no budget restriction for that search, never silently inheriting a stale budget). Each successful search records a session-scoped `SearchRecord` (`search_id`, stay criteria, returned `(hotel_id, rate_id)` pairs, raw results). Subsequent `calculate_quote` and `get_cancellation_policy` calls must match a valid `SearchRecord` for the requested stay and be budget-qualified when a budget is active. A budget-only change on the active search identity reuses matching raw search results without re-invoking `mock_tools.search_availability()` and logs `execution_mode="cache_reuse"`; changes to destination, dates, or adult count trigger a fresh search and prevent reuse of stale results.
- **Reason**: Prevents stale IDs or stale budgets from leaking across searches while avoiding redundant mock-tool calls on budget-only updates.
- **Status**: Confirmed & Implemented (Phase 1.6)

### 6. Verified Results Requirement (Both Quote AND Policy Must Succeed)
- **Decision**: A candidate recommendation is marked verified only when it meets any active budget and both `calculate_quote` and `get_cancellation_policy` have succeeded. Partial or failed retrievals are preserved explicitly without inventing prices or deadlines.
- **Reason**: Enforces grounded answers without hallucinated estimates.
- **Status**: Confirmed

### 7. Structured ToolError Handling & No Stack Traces
- **Decision**: Convert `ToolError` (`.code`, `.message`) and unexpected exceptions into structured error records (`ToolResult`) without exposing internal Python stack traces to customers.
- **Reason**: Keeps failures explainable to both the model and customer while keeping raw diagnostics in logs.
- **Status**: Confirmed

### 8. Bounded Retries for Transient Timeouts Only
- **Decision**: Maximum **2 attempts total** (1 initial attempt + 1 retry) for transient `UPSTREAM_TIMEOUT` errors. **0 retries** for deterministic validation errors (`INVALID_*`, `OUTSIDE_FIXTURE`, `UNKNOWN_*`, `NOT_AVAILABLE`, provenance errors).
- **Reason**: Satisfies bounded retry requirements for `TRAVEL_MOCK_FAIL_TOOL` without wasting calls on deterministic input errors.
- **Status**: Confirmed

### 9. In-Memory Conversation & Session State
- **Decision**: Retain `destination`, `check_in`, `check_out`, `adults`, and `nightly_budget_inr` in-memory across turns within a session (no persistent database).
- **Reason**: Supports Scenario 2 follow-ups cleanly within assignment scope.
- **Status**: Confirmed

### 10. Inspectable JSON Lines (JSONL) Tool Execution Logging
- **Decision**: Record every tool execution attempt and cache reuse in configurable JSONL logs containing `session_id`, `tool_name`, `execution_mode` (`"tool_invocation"` or `"cache_reuse"`), optional `reused_search_id`, `model_arguments`, `tool_arguments`, `assistant_constraints`, `attempt`, `timestamp`, `status`, raw `result` (before budget filtering) or `error` (`code`/`message`), and `duration_ms`.
- **Reason**: Makes tool orchestration, argument separation, cache reuse, retries, and raw results fully inspectable without conflating cache hits with mock-tool calls.
- **Status**: Confirmed & Implemented (Phase 1.6)

### 11. Credential & Secret Hygiene
- **Decision**: Never hardcode or commit API keys, credentials, or `.env` files. Never log credentials.
- **Reason**: Security requirement across all phases.
- **Status**: Confirmed

### 12. Phase 1 Scripted Test Double (`FakeLLMClient`)
- **Decision**: Isolate model interaction behind a provider-independent `LLMClient` interface using normalized dataclasses (`ChatMessage`, `ToolCall`, `ToolResult`, `AssistantResponse`), and implement `FakeLLMClient` for deterministic Phase 1 testing (`travel_assistant/llm_client.py`).
- **Reason**: Enables thorough testing of the agent loop, tool schemas, retries, and state without connecting a live LLM or installing an SDK.
- **Status**: Confirmed & Implemented (Phase 1)

### 13. AI Coding-Tool Disclosure Scope
- **Decision**: Disclose actual AI coding tools and engineering skills used (such as the AI coding assistant and the Ponytail skill) in the submission README. Temporary helper scripts (e.g., `create_docs.py`) are not themselves AI coding tools and should not be misclassified as such.
- **Reason**: Accurate compliance with assignment disclosure requirements.
- **Status**: Confirmed

### 14. Phase 1 Package Layout
- **Decision**: Package the core engine under `travel_assistant/` (`llm_client.py`, `tool_schemas.py`, `validation.py`, `session.py`, `tool_executor.py`, `logging_config.py`, `output.py`, `agent.py`) with `app.py` as the CLI entry point and `tests/` for `unittest` coverage.
- **Reason**: Clean separation between provider interface, deterministic validation/execution, session state, and CLI entry without unnecessary abstractions.
- **Status**: Confirmed & Implemented (Phase 1)

### 15. Strict Tool-Call / Tool-Result Pairing & Session-Unique ID Mapping
- **Decision**: `TravelAgent.run_turn()` assigns session-unique internal `call_id`s via `SessionState.register_tool_call_id()` while preserving `original_call_id` metadata on `ToolCall`, `ToolResult`, and `session.tool_call_id_map`. It passes a fresh copy of tool schemas per `generate()` call and emits structured `TOOL_CALL_LIMIT_REACHED` `role="tool"` messages for any skipped tool calls when `max_tool_calls` is reached mid-batch.
- **Reason**: Guarantees hosted LLM APIs (OpenAI, Anthropic, Gemini) never receive orphaned or colliding `tool_call` IDs across rounds/turns while allowing adapters to correlate back to original provider IDs.
- **Status**: Confirmed & Implemented (Phase 1.6 / Phase 1.8)

### 16. Per-Run Demo Log Isolation & Explicit Scenario Output Paths
- **Decision**: `app.py --demo` generates a unique timestamped+suffixed `session_id` per run so logs are written to distinct `.jsonl` files under `artifacts/tool_logs/` without mixing or overwriting existing evidence. `ToolExecutionLogger` defaults to append (`overwrite=False`) and supports explicit `--log-file` / `overwrite=True` for Phase 3 scenario artifacts.
- **Reason**: Preserves prior evidence safely while keeping Phase 3 scenario file generation clean and predictable.
- **Status**: Confirmed & Implemented (Phase 1.8)

### 17. Runtime LLM Provider & Model Decision (Phase 2A)
- **Decision**: Use Google Gemini Developer API with model `gemini-4-hydrogen` via the stateful Interactions API (`google-genai==3.9.0`, minimum `2.34.0`), `thinking_level="medium"`, `store=True`, and client-side tool execution only (no automatic SDK function execution, no Search/Maps/Computer Use tools).
- **Reason**: `gemini-4-hydrogen` is optimized for fast agentic tool calling with unified 1M context, native `thinking_level` control, and server-side state (`previous_interaction_id`) that preserves thought signatures automatically across `function_call` / `function_result` turns.
- **Cost & Free-Tier Considerations**: `thinking_level="medium"` lowers reasoning token usage compared to `high`/`xhigh`; stateful `store=True` interactions are retained for 1 day on the free tier and 55 days on the paid tier; standard Gemini Developer API rate limits/quotas apply.
- **Status**: Confirmed & Implemented (Phase 2A; awaiting developer manual live test)

### 18. Per-Session Provider State & Delta Tracking
- **Decision**: Extend `LLMClient.generate()` with optional `session_id: str | None = None`, and track per-session `previous_interaction_id` and `synced_message_count` inside `GeminiInteractionsClient`. Only unsent `user` inputs or `function_result` deltas (matched by `original_call_id`) are sent; turn-scoped `system_instruction`, `tools`, and `generation_config` are re-specified per interaction.
- **Reason**: Prevents cross-session interaction-ID leakage and avoids duplicating server-stored assistant/tool messages or tampering with thought signatures.
- **Status**: Confirmed & Implemented (Phase 2A)

### 19. Active Groq Runtime Adapter & Sequential Tool Calling (Phase 2B)
- **Decision**: Use Groq (`GroqChatClient`, `groq==1.7.0`) with `openai/gpt-oss-120b` as the default live runtime provider (`AI_PROVIDER=groq`), while keeping `GeminiInteractionsClient` (`AI_PROVIDER=gemini`) as an optional alternative.
- **Conversation History Difference**: `GroqChatClient` sends the full normalized conversation history (`system`, `user`, `assistant` with `tool_calls`, `tool` with `tool_call_id` + `name` + serialized JSON) on every Chat Completions request; `GeminiInteractionsClient` remains delta-based via `previous_interaction_id`.
- **Sequential Tool-Calling Enforcement**: Groq documents that `openai/gpt-oss-120b` does not support parallel tool calls. `GroqChatClient` sets `parallel_tool_calls=False`, configures `max_retries=0` on the Groq SDK client to avoid conflicting retries, and executes any returned calls sequentially in `TravelAgent` with bounded `429` (`Retry-After` capped at 20s) / transient `5xx` retries only.
- **Status**: Confirmed & Implemented (Phase 2B)

---

## Open Decisions (Deferred to Phase 3)

### 1. Saved Scenario Artifact Packaging Format for Final Submission
- **Detail**: Confirm exact naming/export presentation of the 5 scenario conversation transcripts alongside the JSONL tool logs for submission.
- **Required before**: Phase 3 submission.
- **Status**: Open — JSONL tool logs and in-memory transcripts already structured in Phase 1.

---

## Confirmed Operational Assumptions
- **CLI Interface**: Sufficient for customer interaction; no web UI required.
- **Currency & Timezone**: Prices in whole INR; cancellation deadlines in `Asia/Kolkata` (`+05:30`).
- **Room & Guests**: Single room, adult guests only (`1`–`4`), fixture dates `2027-01-10` to `2027-01-31` (check-out by `2027-02-01`).
