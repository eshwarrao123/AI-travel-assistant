# AI Travel Assistant — Architecture Document (ARCHITECTURE.md)

## Mermaid Architecture Diagram

```mermaid
flowchart TD
    subgraph CLI["CLI / Conversation Entry (app.py)"]
        direction TB
        prompt["Read Customer Input"]
        output["Format Verified Results (output.py)"]
    end

    subgraph Agent["Core Agent Engine (agent.py)"]
        direction TB
        state["Session & Provenance State (session.py)"]
        loop["Bounded Tool-Calling Loop"]
        budget["Post-Search Budget Filter"]
        verified["Verified Results Tracker"]
    end

    subgraph LLM["LLM Client Abstraction (llm_client.py, groq_client.py & gemini_client.py)"]
        direction TB
        iface["LLMClient Interface + Normalized Types"]
        groq["GroqChatClient (openai/gpt-oss-120b, Chat Completions)"]
        gemini["GeminiInteractionsClient (gemini-4-hydrogen, Interactions API)"]
        fake["FakeLLMClient (Offline / Unit Test Double)"]
    end

    subgraph Executor["Deterministic Tool Runtime (tool_executor.py & validation.py)"]
        direction TB
        schemas["Model-Facing Schemas (tool_schemas.py)"]
        validate["Tool Name, Args & Provenance Checks"]
        dispatch["mock_tools.py Dispatch + 2-Attempt Timeout Retry"]
        logs["JSONL Logger (logging_config.py)"]
    end

    prompt --> loop
    loop <--> iface
    loop <--> state
    loop --> validate
    schemas --> iface
    validate --> dispatch
    dispatch --> logs
    dispatch --> budget
    budget --> verified
    verified --> output
```

> Rendered SVG export: [mermaid-diagram.svg](mermaid-diagram.svg)
>
> ![AI Travel Assistant Architecture Diagram](mermaid-diagram.svg)

## Error Handling & Retry Flow

```text
Tool invocation requested (tool_name, model_arguments)
  │
  ├─► Validate tool_name in {search_availability, calculate_quote, get_cancellation_policy}
  │     └─ Invalid ─► Return structured error (UNKNOWN_TOOL), 0 retries
  │
  ├─► Separate assistant constraints (e.g. max_nightly_budget_inr) from Python tool args
  │
  ├─► Validate arguments deterministically (validation.py)
  │     └─ Invalid ─► Return structured error (INVALID_* / OUTSIDE_FIXTURE), 0 retries
  │
  ├─► For calculate_quote / get_cancellation_policy:
  │     Verify session-scoped ID provenance & budget eligibility (session.py)
  │     └─ Mismatch / stale / over-budget ─► Return structured error, 0 retries
  │
  └─► Call mock_tools function (attempt 1)
        ├─ Success ─► Log attempt, record raw result / provenance
        └─ ToolError:
             ├─ code == "UPSTREAM_TIMEOUT" ─► Retry once (max 2 attempts total)
             │     ├─ Retry succeeds ─► Log both attempts, return result
             │     └─ Retry fails ─► Log both attempts, return structured error (no fabricated data)
             └─ Any other ToolError / deterministic error ─► Log attempt, return structured error, 0 retries
```

## Session-State & Provenance Responsibilities

- **Availability search identity**: `(destination, check_in, check_out, adults)`.
- **Budget filtering after search**: `max_nightly_budget_inr` is extracted from the model-facing request, never passed to `mock_tools.search_availability()`, and applied in Python against `nightly_rate_inr` after raw availability results return. An omitted budget on a search sets the active budget for that search to `None` (no stale budget inheritance).
- **Budget-only updates**: When `search_availability` is called with the same `(destination, check_in, check_out, adults)` as the active search and only the budget changed (or via `SessionState.update_budget()`), matching raw availability results are reused without re-invoking `mock_tools.search_availability()`, the new budget filter is reapplied, and `execution_mode="cache_reuse"` is logged.
- **Stay / destination / guest changes**: Changing `destination`, `check_in`, `check_out`, or `adults` creates a new search identity, invalidates stale search results, and triggers a fresh `mock_tools.search_availability()` call.
- **Tool-call/result pairing**: `TravelAgent.run_turn()` assigns session-unique internal `call_id`s via `SessionState.register_tool_call_id()` while preserving `original_call_id` metadata on `ToolCall`, `ToolResult`, and `session.tool_call_id_map`, passes a fresh defensive copy of tool schemas on every `generate()` call, and emits structured `TOOL_CALL_LIMIT_REACHED` `role="tool"` messages for any calls skipped mid-batch when `max_tool_calls` is reached so no orphaned `tool_call` IDs remain in `session.messages`.
- **Session-scoped ID provenance**: Each successful `search_availability` call creates a `SearchRecord` storing `search_id`, `(destination, check_in, check_out, adults)`, returned `(hotel_id, rate_id)` pairs, and raw results. Subsequent `calculate_quote` and `get_cancellation_policy` calls must match a valid `SearchRecord` for the requested stay and an eligible `(hotel_id, rate_id)` pair.
- **Verified results tracking**: Tracks raw availability, budget-qualified candidates, quotes, cancellation policies, and retrieval errors separately; only options with both quote and cancellation policy succeeding (and within budget if specified) are marked as verified recommendations.
- **Conversation essentials**: `destination`, `check_in`, `check_out`, `adults`, `nightly_budget_inr` retained across turns in `SessionState`.

## Component Responsibilities

| Module | Responsibility |
|--------|---------------|
| `app.py` | Interactive CLI entry point (`AI_PROVIDER=groq` default -> `GroqChatClient`, `AI_PROVIDER=gemini` -> `GeminiInteractionsClient`; `python app.py --demo` -> `FakeLLMClient` with unique per-run logs) |
| `prompts/system_prompt.md` | Single source of truth for runtime system instructions loaded by `AgentConfig` and `app.py` |
| `travel_assistant/llm_client.py` | Provider-independent dataclasses (`ChatMessage`, `ToolCall`, `ToolResult`, `AssistantResponse`), `ProviderError` hierarchy, `LLMClient` interface (`session_id` aware), and `FakeLLMClient` |
| `travel_assistant/groq_client.py` | Active Groq Chat Completions adapter (`openai/gpt-oss-120b`, `groq==1.7.0`, full-history message mapping, `parallel_tool_calls=False`, `max_retries=0` SDK config with bounded `429`/`5xx` retries, typed error handling) |
| `travel_assistant/gemini_client.py` | Optional Google Gemini Developer API adapter (`gemini-4-hydrogen`, `google-genai==3.9.0` Interactions API, `thinking_level="medium"`, per-session `previous_interaction_id` + message deltas, typed error handling) |
| `travel_assistant/tool_schemas.py` | Model-facing JSON schemas for the 3 allowed tools only (including optional `max_nightly_budget_inr` on `search_availability`) |
| `travel_assistant/validation.py` | Deterministic validation for destination, strict ISO dates, stay order, fixture range, integer adults (1–4, rejecting booleans), IDs, and budgets |
| `travel_assistant/session.py` | In-memory `SessionState`, `SearchRecord` ID provenance, session-unique `tool_call_id_map`, post-search budget filtering, and `HotelVerificationRecord` tracking |
| `travel_assistant/tool_executor.py` | Controlled dispatcher for the 3 tools, argument separation, provenance checks, max-2-attempt retry on `UPSTREAM_TIMEOUT`, safe error conversion |
| `travel_assistant/agent.py` | Bounded agent execution loop coordinating `SessionState`, `LLMClient`, and `ToolExecutor` |
| `travel_assistant/output.py` | Grounded response formatter distinguishing available, budget-qualified, quoted, verified, and incomplete/failed items with `Asia/Kolkata` timestamps |
| `travel_assistant/logging_config.py` | Configurable JSON Lines (`.jsonl`) logger with safe default append and explicit `overwrite` option preserving raw tool inputs/outputs without credentials |
