"""Unit and integration tests for ToolExecutor, ID provenance, retries, and JSONL logs."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mock_tools import ToolError, calculate_quote, search_availability
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor


class TestToolExecutor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.log_dir = Path(self._tmp.name)
        self.session = SessionState(session_id="test-exec")
        self.logger = ToolExecutionLogger(session_id=self.session.session_id, log_dir=self.log_dir)
        self.executor = ToolExecutor(session=self.session, logger=self.logger)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_goa_search(self, budget: int | None = 6000) -> dict:
        args = {
            "destination": "Goa",
            "check_in": "2027-01-12",
            "check_out": "2027-01-14",
            "adults": 2,
        }
        if budget is not None:
            args["max_nightly_budget_inr"] = budget
        res = self.executor.execute("search_availability", args, call_id="c-search")
        self.assertTrue(res.ok)
        assert res.data is not None
        return res.data

    def test_successful_search_quote_and_policy_with_jsonl_logging(self) -> None:
        search_data = self._run_goa_search(budget=6000)
        self.assertEqual(search_data["raw_result_count"], 3)
        self.assertEqual(len(search_data["results"]), 2)

        quote_res = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
            call_id="c-quote",
        )
        self.assertTrue(quote_res.ok)
        assert quote_res.data is not None
        self.assertEqual(quote_res.data["total_inr"], 10280)

        policy_res = self.executor.execute(
            "get_cancellation_policy",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
            },
            call_id="c-policy",
        )
        self.assertTrue(policy_res.ok)
        assert policy_res.data is not None
        self.assertEqual(policy_res.data["timezone"], "Asia/Kolkata")
        self.assertEqual(policy_res.data["free_cancellation_deadline"], "2027-01-09T18:00:00+05:30")

        # Verify JSONL file has 3 records and raw search output (all 3 Goa hotels) is preserved.
        assert self.logger.log_path is not None
        lines = self.logger.log_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        first_log = json.loads(lines[0])
        self.assertEqual(first_log["session_id"], "test-exec")
        self.assertEqual(first_log["tool_name"], "search_availability")
        self.assertEqual(first_log["attempt"], 1)
        self.assertEqual(first_log["status"], "success")
        self.assertNotIn("max_nightly_budget_inr", first_log["tool_arguments"])
        self.assertEqual(first_log["assistant_constraints"], {"max_nightly_budget_inr": 6000})
        self.assertEqual(len(first_log["result"]["results"]), 3)

    def test_unknown_tool_rejected_with_no_retry(self) -> None:
        res = self.executor.execute("book_hotel", {"hotel_id": "GOA-101"})
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "UNKNOWN_TOOL")
        self.assertEqual(res.attempts, 1)
        self.assertEqual(len(self.logger.records), 1)

    def test_invalid_arguments_rejected_with_no_retry(self) -> None:
        res = self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-14",
                "check_out": "2027-01-12",
                "adults": True,
            },
        )
        self.assertFalse(res.ok)
        self.assertIn(res.error_code, {"INVALID_STAY", "INVALID_GUESTS"})
        self.assertEqual(res.attempts, 1)

    def test_id_not_from_search_rejected(self) -> None:
        # Before any search
        res = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "PROVENANCE_ERROR")

        # After Goa search, Jaipur ID must be rejected
        self._run_goa_search()
        res_jaipur = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "JAI-101",
                "rate_id": "JAI-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertFalse(res_jaipur.ok)
        self.assertEqual(res_jaipur.error_code, "PROVENANCE_ERROR")

    def test_unknown_and_mismatched_hotel_rate_ids_rejected(self) -> None:
        self._run_goa_search()

        res_unknown = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-999",
                "rate_id": "GOA-999-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertFalse(res_unknown.ok)
        self.assertEqual(res_unknown.error_code, "PROVENANCE_ERROR")

        res_mismatch = self.executor.execute(
            "get_cancellation_policy",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-103-SAVER",
                "check_in": "2027-01-12",
            },
        )
        self.assertFalse(res_mismatch.ok)
        self.assertEqual(res_mismatch.error_code, "PROVENANCE_ERROR")

    def test_persistent_simulated_quote_timeout_uses_exactly_two_attempts(self) -> None:
        self._run_goa_search()
        with patch.dict(os.environ, {"TRAVEL_MOCK_FAIL_TOOL": "calculate_quote"}):
            res = self.executor.execute(
                "calculate_quote",
                {
                    "hotel_id": "GOA-101",
                    "rate_id": "GOA-101-FLEX",
                    "check_in": "2027-01-12",
                    "check_out": "2027-01-14",
                    "adults": 2,
                },
            )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "UPSTREAM_TIMEOUT")
        self.assertEqual(res.attempts, 2)
        quote_logs = [r for r in self.logger.records if r["tool_name"] == "calculate_quote"]
        self.assertEqual(len(quote_logs), 2)
        self.assertEqual([r["attempt"] for r in quote_logs], [1, 2])

    def test_transient_timeout_recovers_on_second_attempt(self) -> None:
        self._run_goa_search()
        attempts_seen = 0

        def flaky_quote(**kwargs):
            nonlocal attempts_seen
            attempts_seen += 1
            if attempts_seen == 1:
                raise ToolError("UPSTREAM_TIMEOUT", "Transient timeout.")
            return calculate_quote(**kwargs)

        flaky_executor = ToolExecutor(
            session=self.session,
            logger=self.logger,
            tool_functions={
                "search_availability": self.executor._tool_functions["search_availability"],
                "calculate_quote": flaky_quote,
                "get_cancellation_policy": self.executor._tool_functions["get_cancellation_policy"],
            },
        )
        res = flaky_executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 2)
        assert res.data is not None
        self.assertEqual(res.data["total_inr"], 10280)

    def test_unexpected_exception_does_not_leak_stack_trace(self) -> None:
        self._run_goa_search()

        def crashing_quote(**_kwargs):
            raise RuntimeError("secret internal DB string /traceback/path")

        crash_executor = ToolExecutor(
            session=self.session,
            logger=self.logger,
            tool_functions={
                "search_availability": self.executor._tool_functions["search_availability"],
                "calculate_quote": crashing_quote,
                "get_cancellation_policy": self.executor._tool_functions["get_cancellation_policy"],
            },
        )
        res = crash_executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "INTERNAL_ERROR")
        self.assertEqual(res.attempts, 1)
        assert res.error_message is not None
        self.assertNotIn("secret internal DB string", res.error_message)

    def test_previous_budget_does_not_leak_into_new_unbudgeted_search(self) -> None:
        res_goa = self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 3000,
            },
        )
        self.assertTrue(res_goa.ok)
        assert res_goa.data is not None
        self.assertEqual(res_goa.data["results"], [])

        res_jaipur = self.executor.execute(
            "search_availability",
            {
                "destination": "Jaipur",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertTrue(res_jaipur.ok)
        assert res_jaipur.data is not None
        self.assertIsNone(res_jaipur.data["nightly_budget_inr"])
        self.assertEqual([h["hotel_id"] for h in res_jaipur.data["results"]], ["JAI-101"])
        self.assertFalse(res_jaipur.data["cache_reused"])

    def test_budget_only_search_reuses_raw_results_while_criteria_change_calls_tool(self) -> None:
        search_calls = 0

        def counting_search(**kwargs):
            nonlocal search_calls
            search_calls += 1
            return search_availability(**kwargs)

        counting_executor = ToolExecutor(
            session=self.session,
            logger=self.logger,
            tool_functions={
                "search_availability": counting_search,
                "calculate_quote": self.executor._tool_functions["calculate_quote"],
                "get_cancellation_policy": self.executor._tool_functions["get_cancellation_policy"],
            },
        )

        r1 = counting_executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 3000,
            },
        )
        self.assertTrue(r1.ok)
        self.assertEqual(search_calls, 1)

        # Budget-only change reuses cached raw results without invoking search_availability
        r2 = counting_executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 6000,
            },
        )
        self.assertTrue(r2.ok)
        assert r2.data is not None
        self.assertTrue(r2.data["cache_reused"])
        self.assertEqual(r2.attempts, 0)
        self.assertEqual(search_calls, 1)
        self.assertEqual([h["hotel_id"] for h in r2.data["results"]], ["GOA-101", "GOA-103"])
        self.assertEqual(self.logger.records[-1]["execution_mode"], "cache_reuse")
        self.assertEqual(self.logger.records[-1]["reused_search_id"], "search-1")

        # Changing destination, check-in, check-out, or adults must execute a fresh search
        for changed in (
            {"destination": "Jaipur", "check_in": "2027-01-12", "check_out": "2027-01-14", "adults": 2},
            {"destination": "Jaipur", "check_in": "2027-01-13", "check_out": "2027-01-14", "adults": 2},
            {"destination": "Jaipur", "check_in": "2027-01-13", "check_out": "2027-01-15", "adults": 2},
            {"destination": "Jaipur", "check_in": "2027-01-13", "check_out": "2027-01-15", "adults": 1},
        ):
            before = search_calls
            res = counting_executor.execute("search_availability", changed)
            self.assertTrue(res.ok)
            assert res.data is not None
            self.assertFalse(res.data["cache_reused"])
            self.assertEqual(search_calls, before + 1)

    def test_search_availability_timeout_retries_exactly_twice(self) -> None:
        with patch.dict(os.environ, {"TRAVEL_MOCK_FAIL_TOOL": "search_availability"}):
            res = self.executor.execute(
                "search_availability",
                {
                    "destination": "Goa",
                    "check_in": "2027-01-12",
                    "check_out": "2027-01-14",
                    "adults": 2,
                },
            )
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "UPSTREAM_TIMEOUT")
        self.assertEqual(res.attempts, 2)
        self.assertEqual(len(self.logger.records), 2)
        self.assertTrue(all(r["execution_mode"] == "tool_invocation" for r in self.logger.records))


if __name__ == "__main__":
    unittest.main()
