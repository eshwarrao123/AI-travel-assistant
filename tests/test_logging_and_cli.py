"""Tests for JSONL structured logging, redaction, isolation, and Phase 1 CLI entry."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import app
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor


class TestLoggingAndCLI(unittest.TestCase):
    def test_jsonl_validity_redaction_errors_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            logger_a = ToolExecutionLogger(session_id="sess-a", log_dir=Path(tmp_a))
            logger_b = ToolExecutionLogger(session_id="sess-b", log_dir=Path(tmp_b))

            logger_a.log_attempt(
                tool_name="search_availability",
                model_arguments={
                    "destination": "Goa",
                    "api_key": "should-never-appear",
                    "nested": {"authorization": "Bearer secret", "token": "abc"},
                },
                tool_arguments={"destination": "Goa"},
                assistant_constraints={"max_nightly_budget_inr": 6000},
                attempt=1,
                status="success",
                duration_ms=1.23456,
                result={"results": []},
                execution_mode="tool_invocation",
            )
            logger_a.log_attempt(
                tool_name="search_availability",
                model_arguments={"destination": "Goa", "max_nightly_budget_inr": 4500},
                tool_arguments={"destination": "Goa"},
                assistant_constraints={"max_nightly_budget_inr": 4500},
                attempt=0,
                status="success",
                duration_ms=0.1,
                result={"results": []},
                execution_mode="cache_reuse",
                reused_search_id="search-1",
            )
            logger_b.log_attempt(
                tool_name="calculate_quote",
                model_arguments={"hotel_id": "X"},
                tool_arguments=None,
                assistant_constraints=None,
                attempt=1,
                status="error",
                duration_ms=0.5,
                error_code="INVALID_ARGUMENTS",
                error_message="Missing required argument(s).",
            )

            assert logger_a.log_path is not None and logger_b.log_path is not None
            lines_a = [json.loads(line) for line in logger_a.log_path.read_text(encoding="utf-8").splitlines()]
            lines_b = [json.loads(line) for line in logger_b.log_path.read_text(encoding="utf-8").splitlines()]

            self.assertEqual(len(lines_a), 2)
            self.assertEqual(len(lines_b), 1)
            self.assertEqual(lines_a[0]["model_arguments"]["api_key"], "[REDACTED]")
            self.assertEqual(lines_a[0]["model_arguments"]["nested"]["authorization"], "[REDACTED]")
            self.assertEqual(lines_a[0]["model_arguments"]["nested"]["token"], "[REDACTED]")
            self.assertEqual(lines_a[0]["execution_mode"], "tool_invocation")
            self.assertEqual(lines_a[1]["execution_mode"], "cache_reuse")
            self.assertEqual(lines_a[1]["reused_search_id"], "search-1")
            self.assertEqual(lines_b[0]["status"], "error")
            self.assertEqual(lines_b[0]["error"]["code"], "INVALID_ARGUMENTS")

    def test_app_cli_status_and_isolated_demo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = app.main([])
        self.assertEqual(rc, 0)
        self.assertIn("Phase 2", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp_dir:
            agent = app.build_phase1_demo_agent(log_dir=Path(tmp_dir))
            result = agent.run_turn("Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night.")
            self.assertEqual(len(result.verified_recommendations), 2)
            assert agent.tool_executor.logger.log_path is not None
            self.assertTrue(agent.tool_executor.logger.log_path.exists())
            log_lines = agent.tool_executor.logger.log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log_lines), 5)


if __name__ == "__main__":
    unittest.main()
