"""Tests for JSONL structured logging, redaction, isolation, and Phase 1 CLI entry."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app
from travel_assistant.llm_client import AssistantResponse, FakeLLMClient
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

    def test_app_cli_missing_key_interactive_and_isolated_demo(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_dotenv = Path(tmp_dir) / ".env"
            with patch.object(app, "DEFAULT_DOTENV_PATH", missing_dotenv), patch.dict(
                os.environ, {}, clear=True
            ), redirect_stdout(buf):
                rc = app.main([])
            self.assertEqual(rc, 1)
            self.assertIn("GROQ_API_KEY", buf.getvalue())

            buf_gemini = io.StringIO()
            with patch.object(app, "DEFAULT_DOTENV_PATH", missing_dotenv), patch.dict(
                os.environ, {"AI_PROVIDER": "gemini"}, clear=True
            ), redirect_stdout(buf_gemini):
                rc_gem = app.main([])
            self.assertEqual(rc_gem, 1)
            self.assertIn("GEMINI_API_KEY", buf_gemini.getvalue())

            buf_bad = io.StringIO()
            with patch.object(app, "DEFAULT_DOTENV_PATH", missing_dotenv), patch.dict(
                os.environ, {"AI_PROVIDER": "invalid-provider"}, clear=True
            ), redirect_stdout(buf_bad):
                rc_bad = app.main([])
            self.assertEqual(rc_bad, 1)
            self.assertIn("UNSUPPORTED_PROVIDER", buf_bad.getvalue())

        # Interactive CLI loop with mocked LLM handles turns, empty input, and EOF/exit cleanly
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake = FakeLLMClient(
                script=[AssistantResponse(text="Hello from assistant.")]
            )
            agent = app.build_live_agent(llm_client=fake, log_dir=Path(tmp_dir))
            prompts = iter(["", "Find a hotel in Goa", "exit"])
            cli_out = io.StringIO()
            rc_cli = app.run_interactive_cli(
                agent,
                input_fn=lambda _p: next(prompts),
                output_fn=lambda line: cli_out.write(line + "\n"),
            )
            self.assertEqual(rc_cli, 0)
            self.assertIn("Hello from assistant.", cli_out.getvalue())
            self.assertIn("Session ended.", cli_out.getvalue())

            # Ctrl+C / EOF exits gracefully
            eof_out = io.StringIO()
            rc_eof = app.run_interactive_cli(
                agent,
                input_fn=lambda _p: (_ for _ in ()).throw(EOFError()),
                output_fn=lambda line: eof_out.write(line + "\n"),
            )
            self.assertEqual(rc_eof, 0)
            self.assertIn("Session ended.", eof_out.getvalue())

        with tempfile.TemporaryDirectory() as tmp_dir:
            agent = app.build_phase1_demo_agent(log_dir=Path(tmp_dir))
            result = agent.run_turn("Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night.")
            self.assertEqual(len(result.verified_recommendations), 2)
            assert agent.tool_executor.logger.log_path is not None
            self.assertTrue(agent.tool_executor.logger.log_path.exists())
            log_lines = agent.tool_executor.logger.log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log_lines), 5)

    def test_repeated_demo_runs_create_distinct_jsonl_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            agent1 = app.build_phase1_demo_agent(log_dir=tmp_path)
            agent2 = app.build_phase1_demo_agent(log_dir=tmp_path)

            agent1.run_turn("Demo run 1")
            agent2.run_turn("Demo run 2")

            path1 = agent1.tool_executor.logger.log_path
            path2 = agent2.tool_executor.logger.log_path
            assert path1 is not None and path2 is not None
            self.assertNotEqual(path1, path2)
            self.assertTrue(path1.exists() and path2.exists())

            lines1 = [json.loads(line) for line in path1.read_text(encoding="utf-8").splitlines()]
            lines2 = [json.loads(line) for line in path2.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines1), 5)
            self.assertEqual(len(lines2), 5)
            self.assertNotEqual(lines1[0]["session_id"], lines2[0]["session_id"])

    def test_explicit_log_file_preserves_by_default_and_supports_explicit_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            scenario_file = Path(tmp_dir) / "scenario1.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = app.main(["--demo", "--log-file", str(scenario_file)])
                rc2 = app.main(["--demo", "--log-file", str(scenario_file)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            lines_appended = scenario_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines_appended), 10)

            with redirect_stdout(buf):
                rc3 = app.main(["--demo", "--log-file", str(scenario_file), "--overwrite-log"])
            self.assertEqual(rc3, 0)
            lines_overwritten = [
                json.loads(line) for line in scenario_file.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(lines_overwritten), 5)


if __name__ == "__main__":
    unittest.main()
