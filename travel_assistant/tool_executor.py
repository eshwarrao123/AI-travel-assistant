"""Controlled tool dispatcher with validation, provenance checks, and bounded timeout retries."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from mock_tools import TOOL_FUNCTIONS, ToolError
from travel_assistant.llm_client import ToolResult
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.session import SessionState
from travel_assistant.validation import ValidationError, validate_tool_arguments

MAX_TIMEOUT_ATTEMPTS = 2
RETRYABLE_ERROR_CODES = frozenset({"UPSTREAM_TIMEOUT"})


class ToolExecutor:
    """Validates, dispatches, retries (timeouts only), and logs the three supported tools."""

    def __init__(
        self,
        session: SessionState,
        logger: ToolExecutionLogger | None = None,
        tool_functions: dict[str, Callable[..., dict[str, Any]]] | None = None,
        max_timeout_attempts: int = MAX_TIMEOUT_ATTEMPTS,
    ) -> None:
        if max_timeout_attempts < 1:
            raise ValueError("max_timeout_attempts must be at least 1.")
        self.session = session
        self.logger = logger or ToolExecutionLogger(session_id=session.session_id)
        self._tool_functions = tool_functions if tool_functions is not None else TOOL_FUNCTIONS
        self.max_timeout_attempts = max_timeout_attempts

    def execute(
        self,
        tool_name: str,
        model_arguments: Any,
        call_id: str = "call-1",
    ) -> ToolResult:
        """Execute a single model tool request deterministically."""
        start_wall = time.perf_counter()
        try:
            tool_args, assistant_constraints = validate_tool_arguments(
                tool_name, model_arguments
            )
        except ValidationError as exc:
            self.logger.log_attempt(
                tool_name=tool_name,
                model_arguments=model_arguments,
                tool_arguments=None,
                assistant_constraints=None,
                attempt=1,
                status="error",
                duration_ms=(time.perf_counter() - start_wall) * 1000.0,
                error_code=exc.code,
                error_message=exc.message,
            )
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                ok=False,
                error_code=exc.code,
                error_message=exc.message,
                attempts=1,
            )

        if tool_name == "search_availability":
            budget = assistant_constraints.get("max_nightly_budget_inr")
            active = self.session.active_search
            if (
                active is not None
                and active.matches_identity(
                    tool_args["destination"],
                    tool_args["check_in"],
                    tool_args["check_out"],
                    tool_args["adults"],
                )
                and self.session.nightly_budget_inr != budget
            ):
                filter_result = self.session.update_budget(budget)
                assert filter_result is not None
                cached_raw = {
                    "currency": "INR",
                    "check_in": active.check_in,
                    "check_out": active.check_out,
                    "adults": active.adults,
                    "results": active.raw_results,
                }
                self.logger.log_attempt(
                    tool_name=tool_name,
                    model_arguments=model_arguments,
                    tool_arguments=tool_args,
                    assistant_constraints=assistant_constraints,
                    attempt=0,
                    status="success",
                    duration_ms=(time.perf_counter() - start_wall) * 1000.0,
                    result=cached_raw,
                    execution_mode="cache_reuse",
                    reused_search_id=active.search_id,
                )
                payload = self._build_search_payload(
                    search_id=active.search_id,
                    raw_result=cached_raw,
                    tool_args=tool_args,
                    filter_result=filter_result,
                    cache_reused=True,
                )
                return ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=True,
                    data=payload,
                    attempts=0,
                )

        if tool_name in ("calculate_quote", "get_cancellation_policy"):
            valid_prov, prov_code, prov_msg = self.session.validate_provenance(
                tool_name=tool_name,
                hotel_id=tool_args["hotel_id"],
                rate_id=tool_args["rate_id"],
                check_in=tool_args["check_in"],
                check_out=tool_args.get("check_out"),
                adults=tool_args.get("adults"),
            )
            if not valid_prov:
                self.logger.log_attempt(
                    tool_name=tool_name,
                    model_arguments=model_arguments,
                    tool_arguments=tool_args,
                    assistant_constraints=assistant_constraints,
                    attempt=1,
                    status="error",
                    duration_ms=(time.perf_counter() - start_wall) * 1000.0,
                    error_code=prov_code,
                    error_message=prov_msg,
                )
                return ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    error_code=prov_code,
                    error_message=prov_msg,
                    attempts=1,
                )

        tool_fn = self._tool_functions.get(tool_name)
        if tool_fn is None:
            msg = f"Tool implementation unavailable: {tool_name}."
            self.logger.log_attempt(
                tool_name=tool_name,
                model_arguments=model_arguments,
                tool_arguments=tool_args,
                assistant_constraints=assistant_constraints,
                attempt=1,
                status="error",
                duration_ms=(time.perf_counter() - start_wall) * 1000.0,
                error_code="TOOL_UNAVAILABLE",
                error_message=msg,
            )
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                ok=False,
                error_code="TOOL_UNAVAILABLE",
                error_message=msg,
                attempts=1,
            )

        for attempt in range(1, self.max_timeout_attempts + 1):
            attempt_start = time.perf_counter()
            try:
                raw_result = tool_fn(**tool_args)
            except ToolError as exc:
                duration_ms = (time.perf_counter() - attempt_start) * 1000.0
                self.logger.log_attempt(
                    tool_name=tool_name,
                    model_arguments=model_arguments,
                    tool_arguments=tool_args,
                    assistant_constraints=assistant_constraints,
                    attempt=attempt,
                    status="error",
                    duration_ms=duration_ms,
                    error_code=exc.code,
                    error_message=exc.message,
                )
                if exc.code in RETRYABLE_ERROR_CODES and attempt < self.max_timeout_attempts:
                    continue
                self._record_failure(tool_name, tool_args, exc.code, exc.message)
                return ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    error_code=exc.code,
                    error_message=exc.message,
                    attempts=attempt,
                )
            except Exception as exc:  # noqa: BLE001 — never expose internal stack traces
                duration_ms = (time.perf_counter() - attempt_start) * 1000.0
                safe_msg = f"Unexpected tool failure ({type(exc).__name__})."
                self.logger.log_attempt(
                    tool_name=tool_name,
                    model_arguments=model_arguments,
                    tool_arguments=tool_args,
                    assistant_constraints=assistant_constraints,
                    attempt=attempt,
                    status="error",
                    duration_ms=duration_ms,
                    error_code="INTERNAL_ERROR",
                    error_message=safe_msg,
                )
                self._record_failure(tool_name, tool_args, "INTERNAL_ERROR", safe_msg)
                return ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    error_code="INTERNAL_ERROR",
                    error_message="An internal error occurred while running the tool.",
                    attempts=attempt,
                )

            duration_ms = (time.perf_counter() - attempt_start) * 1000.0
            # Log raw tool output BEFORE post-search budget filtering.
            self.logger.log_attempt(
                tool_name=tool_name,
                model_arguments=model_arguments,
                tool_arguments=tool_args,
                assistant_constraints=assistant_constraints,
                attempt=attempt,
                status="success",
                duration_ms=duration_ms,
                result=raw_result,
            )
            payload = self._apply_success_state(
                tool_name, tool_args, assistant_constraints, raw_result
            )
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                ok=True,
                data=payload,
                attempts=attempt,
            )

        # Unreachable because loop returns on final attempt.
        raise AssertionError("Unreachable tool execution state.")

    @staticmethod
    def _build_search_payload(
        *,
        search_id: str,
        raw_result: dict[str, Any],
        tool_args: dict[str, Any],
        filter_result: Any,
        cache_reused: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "search_id": search_id,
            "currency": raw_result.get("currency", "INR"),
            "check_in": raw_result.get("check_in", tool_args["check_in"]),
            "check_out": raw_result.get("check_out", tool_args["check_out"]),
            "adults": raw_result.get("adults", tool_args["adults"]),
            "raw_result_count": filter_result.raw_count,
            "nightly_budget_inr": filter_result.budget_inr,
            "over_budget_count": len(filter_result.excluded_results),
            "results": filter_result.eligible_results,
            "cache_reused": cache_reused,
        }
        if filter_result.budget_inr is not None:
            payload["budget_assumption"] = (
                "Nightly budget refers to the room price per night before taxes and fees."
            )
        return payload

    def _apply_success_state(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        assistant_constraints: dict[str, Any],
        raw_result: dict[str, Any],
    ) -> dict[str, Any]:
        if tool_name == "search_availability":
            budget = assistant_constraints.get("max_nightly_budget_inr")
            record, filter_result = self.session.record_search_result(
                destination=tool_args["destination"],
                check_in=tool_args["check_in"],
                check_out=tool_args["check_out"],
                adults=tool_args["adults"],
                raw_results=raw_result.get("results", []),
                nightly_budget_inr=budget,
            )
            return self._build_search_payload(
                search_id=record.search_id,
                raw_result=raw_result,
                tool_args=tool_args,
                filter_result=filter_result,
                cache_reused=False,
            )

        if tool_name == "calculate_quote":
            self.session.record_quote_success(
                tool_args["hotel_id"], tool_args["rate_id"], raw_result
            )
            return raw_result

        self.session.record_policy_success(
            tool_args["hotel_id"], tool_args["rate_id"], raw_result
        )
        return raw_result

    def _record_failure(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        code: str,
        message: str,
    ) -> None:
        if tool_name == "calculate_quote":
            self.session.record_quote_failure(
                tool_args["hotel_id"], tool_args["rate_id"], code, message
            )
        elif tool_name == "get_cancellation_policy":
            self.session.record_policy_failure(
                tool_args["hotel_id"], tool_args["rate_id"], code, message
            )
