# Phase 1.6 — Critical Bug Fixes & Regression Report (`PHASE1_FIX_REPORT.md`)

**Status:** All HIGH, MEDIUM, and LOW findings from [PHASE1_REVIEW.md](file:///d:/Antigrav-projects/AI-travel-assistant/PHASE1_REVIEW.md) have been resolved and verified with regression tests. Phase 2 has **not** been started and no live LLM provider is connected.

---

## 1. Original Audit Findings & Corrections

### Finding 1 (HIGH) — Tool-Call / Tool-Result Pairing on `max_tool_calls` Limit
- **Original audit finding**: `TravelAgent.run_turn()` appended an `assistant` message containing all requested `tool_calls`, then returned early when `max_tool_calls` was reached mid-batch, leaving orphaned `tool_call` IDs in `session.messages` without matching `role="tool"` responses.
- **Root cause**: Early `return` inside the `for tool_call in ...` loop bypassed emitting tool-result messages for remaining calls in the batch, and missing/duplicate `call_id`s were not normalized.
- **Files modified**: `travel_assistant/agent.py`.
- **Correction implemented**:
  - Added `TravelAgent._normalize_tool_calls()` to preserve valid unique `call_id`s and deterministically repair missing or duplicate IDs across both the assistant `tool_calls` list and emitted `tool_result`s.
  - When `calls_executed >= self.config.max_tool_calls`, remaining calls in the batch are **not** executed; each receives a structured `ToolResult(ok=False, error_code="TOOL_CALL_LIMIT_REACHED", attempts=0)` appended as a `ChatMessage(role="tool", ...)` paired with its exact `call_id`.
  - After all calls in the batch are accounted for, `run_turn()` appends the final assistant limit message and returns `hit_execution_limit=True`, preventing any further rounds.
- **Regression tests added** (`tests/test_agent.py`):
  - `test_agent_stops_at_configured_execution_limit` (asserts `_assert_valid_tool_pairing`, 4 `role="tool"` messages for 4 calls, `TOOL_CALL_LIMIT_REACHED` on skipped calls, and final assistant message).
  - `test_three_calls_mixed_text_and_multiple_rounds_preserve_order`.
  - `test_missing_and_duplicate_call_ids_and_malformed_arguments`.
  - `test_tool_call_limit_prevents_subsequent_round_execution`.

### Finding 2 (HIGH) — Stale `nightly_budget_inr` Leakage Across Unbudgeted Searches
- **Original audit finding**: `SessionState.record_search_result()` only updated `self.nightly_budget_inr` when `nightly_budget_inr is not None`, causing an earlier search's budget (e.g., INR 3,000) to silently filter a subsequent unbudgeted search.
- **Root cause**: `record_search_result()` treated `None` as "keep prior budget" instead of "no budget restriction for this search".
- **Files modified**: `travel_assistant/session.py`.
- **Correction implemented**:
  - Updated `SessionState.record_search_result()` to set `self.nightly_budget_inr = None if nightly_budget_inr is None else validate_budget(nightly_budget_inr)`.
  - Retained explicit conversational preference retention in `SessionState` separate from per-search constraints passed by the model.
- **Regression tests added**:
  - `test_new_unbudgeted_record_search_result_clears_previous_budget` (`tests/test_session.py`).
  - `test_previous_budget_does_not_leak_into_new_unbudgeted_search` (`tests/test_tool_executor.py`).

### Finding 3 (MEDIUM) — Single-Date Validation Skipped in `update_preferences()`
- **Original audit finding**: `SessionState.update_preferences(check_in=...)` without `check_out` skipped date validation, storing malformed date strings until both dates were present.
- **Root cause**: Validation only ran inside `if new_check_in is not None and new_check_out is not None:`.
- **Files modified**: `travel_assistant/session.py`.
- **Correction implemented**:
  - Added individual `validate_iso_date(check_in)` and `validate_iso_date(check_out)` calls whenever either date is supplied, while preserving legitimate partial-date states and running `validate_stay_dates()` once both dates are available.
- **Regression tests added**:
  - `test_partial_date_validation_and_legitimate_incremental_updates` (`tests/test_session.py`).

### Finding 4 (MEDIUM) — Test Coverage Gaps
- **Original audit finding**: Missing tests for `session.messages` pairing invariants, mixed text + `tool_calls`, adult-count change invalidation, `TRAVEL_MOCK_FAIL_TOOL=search_availability`, JSONL secret redaction, and `app.py` CLI behavior.
- **Files created/modified**: `tests/test_agent.py`, `tests/test_session.py`, `tests/test_tool_executor.py`, `tests/test_logging_and_cli.py`.
- **Regression tests added**: Expanded suite from 35 to 47 tests covering all items in Section 6 of the Phase 1.6 specification, including isolated temporary log directories.

### Finding 5 (MEDIUM) — Budget-Only Raw-Search Reuse via `ToolExecutor`
- **Original audit finding**: `TravelAgent` / `ToolExecutor` lacked a path to reuse matching raw availability results when only the budget changed, unnecessarily re-calling `mock_tools.search_availability()` and lacking cache-reuse log distinction.
- **Root cause**: `ToolExecutor.execute()` always dispatched `search_availability` to `mock_tools` without checking whether `session.active_search` already matched `(destination, check_in, check_out, adults)` with only a changed budget.
- **Files modified**: `travel_assistant/tool_executor.py`, `travel_assistant/logging_config.py`.
- **Correction implemented**:
  - Added budget-only cache reuse in `ToolExecutor.execute()` when `active.matches_identity(destination, check_in, check_out, adults)` and `session.nightly_budget_inr != budget`: calls `session.update_budget(budget)` without invoking `mock_tools.search_availability()`, preserves raw results, sets `cache_reused=True` in the tool response payload, and logs `execution_mode="cache_reuse"`, `attempt=0`, and `reused_search_id`.
  - Any change to destination, check-in, check-out, or adults executes a fresh `mock_tools.search_availability()` call (`execution_mode="tool_invocation"`).
- **Regression tests added**:
  - `test_budget_only_search_reuses_raw_results_while_criteria_change_calls_tool` (`tests/test_tool_executor.py`).
  - `test_jsonl_validity_redaction_errors_and_isolation` (`tests/test_logging_and_cli.py`).

### Finding 6 (LOW) — Shared `_tool_schemas` Reference Passed Across Rounds
- **Original audit finding**: `TravelAgent` reused a single `self._tool_schemas` list across `LLMClient.generate()` calls, risking cross-round mutation by provider adapters.
- **Files modified**: `travel_assistant/agent.py`.
- **Correction implemented**: Removed `self._tool_schemas` and passed a fresh `get_tool_schemas()` copy on every `llm_client.generate()` call.
- **Regression tests added**:
  - `test_tool_schema_isolation_across_rounds` (`tests/test_agent.py`).

---

## 2. Files Modified & Created in Phase 1.6
- **Modified implementation**:
  - `travel_assistant/agent.py`
  - `travel_assistant/session.py`
  - `travel_assistant/tool_executor.py`
  - `travel_assistant/logging_config.py`
- **Modified/added tests**:
  - `tests/test_agent.py`
  - `tests/test_session.py`
  - `tests/test_tool_executor.py`
  - `tests/test_logging_and_cli.py` (new)
- **Updated documentation**:
  - `TRD.md`, `ARCHITECTURE.md`, `TOOL_FLOW.md`, `IMPLEMENTATION_PLAN.md`, `DECISIONS.md`
- **Unmodified protected files**:
  - `PHASE1_REVIEW.md` (kept intact as historical audit)
  - Starter files (`ASSIGNMENT.txt`, `START_HERE.txt`, `mock_tools.py`, `hotels.json`, `example_usage.py`)
- **Report created**:
  - `PHASE1_FIX_REPORT.md`

---

## 3. Actual Verification Results (Python 3.12.10)

| Command | Exit Code | Observed Result |
|---|---|---|
| `python -m unittest discover -s tests -v` | `0` | **47 tests ran in 0.142s — OK** (all tests use isolated `tempfile.TemporaryDirectory()` for logs) |
| `python example_usage.py` | `0` | Returned Goa availability (3 hotels), Palm Grove quote (`total_inr: 10280`), policy (`2027-01-09T18:00:00+05:30`) |
| `python app.py --demo` | `0` | Executed Scenario 1 (`Verified recommendations count: 2`); appended 5 JSONL records (`execution_mode: "tool_invocation"`) to `artifacts/tool_logs/phase1-demo-scenario1.jsonl` |
| `python app.py` | `0` | Printed Phase 1 core-engine notice without requiring API keys |

### Starter File Integrity Hashes (SHA-256)
- `ASSIGNMENT.txt`: `698E2C22740A0FF4DBDCACB2E66D2921C8156692CF019476C7071BADE66B1407`
- `START_HERE.txt`: `A9B29B2823A5936F6D6FF4471869839BDF19E3A4EC0A51230D5AA7F46413D53B`
- `mock_tools.py`: `EA648A4386BF8E10CB965BBFEF4646505082C263EAA4C3C10C542C3AA139FEA9`
- `hotels.json`: `585AE8E60044D05CFCD24F7218C69643FD19F0FB89C2B71F90567AB9B40D6361`
- `example_usage.py`: `9AA3988C1FADDCA536A0B23BA01FBFA4F04AFBCBB3DAF6B6E7E0C3A788DC32A7`

---

## 4. Remaining Issues & Next Steps
- **No remaining HIGH or MEDIUM defects** in the Phase 1 core engine or deterministic runtime.
- Live LLM provider selection, concrete `LLMClient` adapter implementation, interactive CLI chat wiring, and saved 5-scenario live transcripts remain intentionally scoped to **Phase 2 / Phase 3**, pending independent re-review before Phase 2 begins.
