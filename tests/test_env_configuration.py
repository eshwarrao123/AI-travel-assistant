"""Offline tests for dotenv loading, env precedence, secret safety, Git ignore rules, and client config."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from google.genai import types as genai_types

import app
from travel_assistant.gemini_client import (
    DEFAULT_THINKING_LEVEL,
    GEMINI_MODEL_ID,
    GeminiConfigurationError,
    GeminiInteractionsClient,
)
from travel_assistant.groq_client import GROQ_MODEL_ID, GroqChatClient, GroqConfigurationError
from travel_assistant.llm_client import ProviderConfigurationError
from travel_assistant.logging_config import ToolExecutionLogger

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestEnvironmentConfiguration(unittest.TestCase):
    def test_dotenv_loading_and_optional_model_defaults(self) -> None:
        fake_key = "placeholder-dotenv-key-value"
        fake_groq_key = "gsk-placeholder-dotenv-key"
        with tempfile.TemporaryDirectory() as tmp_dir:
            dotenv_path = Path(tmp_dir) / ".env"
            dotenv_path.write_text(
                f"GEMINI_API_KEY={fake_key}\nGROQ_API_KEY={fake_groq_key}\n",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True), patch(
                "google.genai.Client"
            ) as mock_gemini_client, patch("groq.Groq") as mock_groq_client:
                mock_gemini_client.return_value = object()
                mock_groq_client.return_value = object()
                loaded = app.load_local_env(dotenv_path)
                self.assertTrue(loaded)
                self.assertEqual(os.environ.get("GEMINI_API_KEY"), fake_key)
                self.assertEqual(os.environ.get("GROQ_API_KEY"), fake_groq_key)
                self.assertIsNone(os.environ.get("GEMINI_MODEL"))
                self.assertIsNone(os.environ.get("GROQ_MODEL"))

                gemini_client = GeminiInteractionsClient.from_env()
                self.assertEqual(gemini_client.model, GEMINI_MODEL_ID)
                self.assertEqual(gemini_client.thinking_level, DEFAULT_THINKING_LEVEL)
                mock_gemini_client.assert_called_once_with(
                    api_key=fake_key,
                    http_options=genai_types.HttpOptions(timeout=60000),
                )

                groq_client = GroqChatClient.from_env()
                self.assertEqual(groq_client.model, GROQ_MODEL_ID)
                mock_groq_client.assert_called_once_with(
                    api_key=fake_groq_key,
                    max_retries=0,
                    timeout=60.0,
                )

    def test_provider_selection_from_env(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(app.resolve_provider(), "groq")

        with patch.dict(os.environ, {"AI_PROVIDER": "GROQ"}, clear=True):
            self.assertEqual(app.resolve_provider(), "groq")

        with patch.dict(os.environ, {"AI_PROVIDER": "gemini"}, clear=True):
            self.assertEqual(app.resolve_provider(), "gemini")

        with patch.dict(os.environ, {"AI_PROVIDER": "anthropic"}, clear=True):
            with self.assertRaises(ProviderConfigurationError) as ctx:
                app.resolve_provider()
            self.assertEqual(ctx.exception.code, "UNSUPPORTED_PROVIDER")

    def test_existing_os_env_takes_precedence_over_dotenv(self) -> None:
        os_key = "os-env-priority-key"
        os_model = "gemini-4-hydrogen"
        with tempfile.TemporaryDirectory() as tmp_dir:
            dotenv_path = Path(tmp_dir) / ".env"
            dotenv_path.write_text(
                "GEMINI_API_KEY=dotenv-secondary-key\nGEMINI_MODEL=secondary-model\n",
                encoding="utf-8",
            )

            with patch.dict(
                os.environ,
                {"GEMINI_API_KEY": os_key, "GEMINI_MODEL": os_model},
                clear=True,
            ), patch("google.genai.Client") as mock_client:
                mock_client.return_value = object()
                app.load_local_env(dotenv_path)
                self.assertEqual(os.environ.get("GEMINI_API_KEY"), os_key)
                self.assertEqual(os.environ.get("GEMINI_MODEL"), os_model)

                client = GeminiInteractionsClient.from_env()
                self.assertEqual(client.model, os_model)
                mock_client.assert_called_once_with(
                    api_key=os_key,
                    http_options=genai_types.HttpOptions(timeout=60000),
                )

    def test_missing_api_key_and_missing_dotenv_fails_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_dotenv = Path(tmp_dir) / ".env"
            buf = io.StringIO()
            with patch.object(app, "DEFAULT_DOTENV_PATH", missing_dotenv), patch.dict(
                os.environ, {}, clear=True
            ), redirect_stdout(buf):
                self.assertFalse(app.load_local_env())
                with self.assertRaises(GroqConfigurationError) as gctx:
                    GroqChatClient.from_env()
                self.assertEqual(gctx.exception.code, "MISSING_API_KEY")
                with self.assertRaises(GeminiConfigurationError) as ctx:
                    GeminiInteractionsClient.from_env()
                self.assertEqual(ctx.exception.code, "MISSING_API_KEY")
                rc = app.main([])
                self.assertEqual(rc, 1)
                self.assertIn("MISSING_API_KEY", buf.getvalue())
                self.assertIn("GROQ_API_KEY", buf.getvalue())

    def test_no_secret_leakage_in_logs_or_cli_output(self) -> None:
        fake_secret = "super-secret-placeholder-never-log"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dotenv_path = tmp_path / ".env"
            dotenv_path.write_text(f"GEMINI_API_KEY={fake_secret}\n", encoding="utf-8")

            logger = ToolExecutionLogger(session_id="sess-sec", log_dir=tmp_path)
            logger.log_attempt(
                tool_name="search_availability",
                model_arguments={
                    "destination": "Goa",
                    "api_key": fake_secret,
                    "headers": {"x-goog-api-key": fake_secret, "authorization": f"Bearer {fake_secret}"},
                },
                tool_arguments={"destination": "Goa"},
                assistant_constraints={},
                attempt=1,
                status="success",
                duration_ms=1.0,
                result={"results": []},
            )
            assert logger.log_path is not None
            raw_log = logger.log_path.read_text(encoding="utf-8")
            self.assertNotIn(fake_secret, raw_log)
            parsed = json.loads(raw_log.splitlines()[0])
            self.assertEqual(parsed["model_arguments"]["api_key"], "[REDACTED]")
            self.assertEqual(parsed["model_arguments"]["headers"]["x-goog-api-key"], "[REDACTED]")
            self.assertEqual(parsed["model_arguments"]["headers"]["authorization"], "[REDACTED]")

            # Ensure build_live_agent + run_interactive_cli output never prints the key
            with patch.object(app, "DEFAULT_DOTENV_PATH", dotenv_path), patch.dict(
                os.environ, {"AI_PROVIDER": "gemini"}, clear=True
            ), patch("google.genai.Client") as mock_client:
                mock_client.return_value = object()
                agent = app.build_live_agent(log_dir=tmp_path)
                cli_out = io.StringIO()
                app.run_interactive_cli(
                    agent,
                    input_fn=lambda _p: "exit",
                    output_fn=lambda line: cli_out.write(line + "\n"),
                )
                self.assertNotIn(fake_secret, cli_out.getvalue())

            dotenv_groq_path = tmp_path / ".env.groq"
            dotenv_groq_path.write_text(f"GROQ_API_KEY={fake_secret}\n", encoding="utf-8")
            with patch.object(app, "DEFAULT_DOTENV_PATH", dotenv_groq_path), patch.dict(
                os.environ, {}, clear=True
            ), patch("groq.Groq") as mock_groq:
                mock_groq.return_value = object()
                agent_groq = app.build_live_agent(log_dir=tmp_path)
                cli_out_groq = io.StringIO()
                app.run_interactive_cli(
                    agent_groq,
                    input_fn=lambda _p: "exit",
                    output_fn=lambda line: cli_out_groq.write(line + "\n"),
                )
                self.assertNotIn(fake_secret, cli_out_groq.getvalue())

    def test_gitignore_excludes_env_and_allows_env_example(self) -> None:
        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        lines = [line.strip() for line in gitignore_text.splitlines()]
        self.assertIn(".env", lines)
        self.assertIn(".env.*", lines)
        self.assertIn("!.env.example", lines)

        res_env = subprocess.run(
            ["git", "check-ignore", ".env"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_env.returncode, 0)

        res_example = subprocess.run(
            ["git", "check-ignore", ".env.example"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_example.returncode, 1)

        example_path = REPO_ROOT / ".env.example"
        self.assertTrue(example_path.is_file())
        example_text = example_path.read_text(encoding="utf-8")
        self.assertIn("AI_PROVIDER=groq", example_text)
        self.assertIn("GROQ_API_KEY=your_groq_api_key_here", example_text)
        self.assertIn("GROQ_MODEL=openai/gpt-oss-120b", example_text)
        self.assertNotIn("AIza", example_text)
        self.assertNotIn("gsk_", example_text)


if __name__ == "__main__":
    unittest.main()
