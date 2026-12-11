"""Unit tests for GeminiInteractionsClient using mocked google-genai SDK responses."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import _interactions_errors as interactions_errors
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import httpx2 as httpx

from travel_assistant.agent import AgentConfig, TravelAgent, load_system_prompt
from travel_assistant.gemini_client import (
    DEFAULT_THINKING_LEVEL,
    GEMINI_MODEL_ID,
    GeminiAuthenticationError,
    GeminiConfigurationError,
    GeminiInteractionsClient,
    GeminiInvalidRequestError,
    GeminiPermissionError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiServiceError,
    GeminiTimeoutError,
    to_gemini_tool_declarations,
)
from travel_assistant.llm_client import ChatMessage, ToolResult
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor
from travel_assistant.tool_schemas import ALLOWED_TOOL_NAMES, get_tool_schemas


def _thought_step(summary: str = "private reasoning", signature: str = "sig-opaque") -> SimpleNamespace:
    return SimpleNamespace(type="thought", summary=summary, signature=signature)


def _function_call_step(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(type="function_call", id=call_id, name=name, arguments=arguments)


def _model_output_step(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="model_output",
        content=[SimpleNamespace(type="text", text=text)],
    )


def _interaction(
    interaction_id: str,
    steps: list[SimpleNamespace],
    *,
    output_text: str | None = None,
    status: str = "completed",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=interaction_id,
        steps=steps,
        output_text=output_text,
        status=status,
    )


class _StubInteractionsResource:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._outcomes:
            raise AssertionError("Unexpected extra interactions.create() call.")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _StubSDKClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.interactions = _StubInteractionsResource(outcomes)


class TestGeminiClient(unittest.TestCase):
    def test_from_env_initialisation_and_missing_key(self) -> None:
        env_clean = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        with patch.dict(os.environ, env_clean, clear=True):
            with self.assertRaises(GeminiConfigurationError) as ctx:
                GeminiInteractionsClient.from_env()
            self.assertEqual(ctx.exception.code, "MISSING_API_KEY")
            self.assertIn("GEMINI_API_KEY", ctx.exception.message)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "   "}, clear=True):
            with self.assertRaises(GeminiConfigurationError):
                GeminiInteractionsClient.from_env()

        fake_secret = "test-placeholder-key-not-real"
        with patch.dict(os.environ, {"GEMINI_API_KEY": fake_secret}, clear=True), patch(
            "google.genai.Client"
        ) as mock_client_cls:
            mock_client_cls.return_value = _StubSDKClient([])
            client = GeminiInteractionsClient.from_env()
            self.assertEqual(client.model, GEMINI_MODEL_ID)
            self.assertEqual(client.thinking_level, DEFAULT_THINKING_LEVEL)
            mock_client_cls.assert_called_once()
            self.assertEqual(mock_client_cls.call_args.kwargs["api_key"], fake_secret)
            http_opts = mock_client_cls.call_args.kwargs["http_options"]
            self.assertIsInstance(http_opts, genai_types.HttpOptions)
            self.assertEqual(http_opts.timeout, 60000)
            self.assertEqual(client.request_timeout_seconds, 60.0)
            self.assertNotIn("enterprise", mock_client_cls.call_args.kwargs)
            self.assertNotIn("vertexai", mock_client_cls.call_args.kwargs)
            self.assertNotIn("project", mock_client_cls.call_args.kwargs)
            self.assertNotIn("location", mock_client_cls.call_args.kwargs)

        # Optional GEMINI_MODEL override and blank fallback
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": fake_secret, "GEMINI_MODEL": "  "},
            clear=True,
        ), patch("google.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = _StubSDKClient([])
            client_blank = GeminiInteractionsClient.from_env()
            self.assertEqual(client_blank.model, GEMINI_MODEL_ID)

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": fake_secret, "GEMINI_MODEL": "gemini-4-hydrogen"},
            clear=True,
        ), patch("google.genai.Client") as mock_client_cls:
            mock_client_cls.return_value = _StubSDKClient([])
            client_env_model = GeminiInteractionsClient.from_env()
            self.assertEqual(client_env_model.model, "gemini-4-hydrogen")
            client_explicit = GeminiInteractionsClient.from_env(model="custom-override-model")
            self.assertEqual(client_explicit.model, "custom-override-model")

    def test_function_schema_conversion_and_tool_allowlist(self) -> None:
        declarations = to_gemini_tool_declarations(get_tool_schemas())
        self.assertEqual([d["name"] for d in declarations], list(ALLOWED_TOOL_NAMES))
        for decl in declarations:
            self.assertEqual(decl["type"], "function")
            self.assertNotIn("additionalProperties", decl["parameters"])
        search_props = declarations[0]["parameters"]["properties"]
        self.assertIn("max_nightly_budget_inr", search_props)
        self.assertNotIn("exclusiveMinimum", search_props["max_nightly_budget_inr"])
        self.assertEqual(search_props["max_nightly_budget_inr"]["minimum"], 1)

        with self.assertRaises(GeminiInvalidRequestError):
            to_gemini_tool_declarations([{"name": "google_search", "parameters": {}}])

    def test_text_only_response_hides_thoughts_and_passes_config(self) -> None:
        sdk = _StubSDKClient(
            [
                _interaction(
                    "int-1",
                    [
                        _thought_step("do not expose this", "sig-1"),
                        _model_output_step("What are your check-in and check-out dates?"),
                    ],
                    output_text="What are your check-in and check-out dates?",
                )
            ]
        )
        client = GeminiInteractionsClient(sdk_client=sdk, retry_delay_seconds=0.0)
        prompt = load_system_prompt()
        resp = client.generate(
            messages=[ChatMessage(role="user", content="Find a hotel in Goa for 2 adults.")],
            tool_schemas=get_tool_schemas(),
            system_prompt=prompt,
            session_id="sess-text",
        )
        self.assertEqual(resp.text, "What are your check-in and check-out dates?")
        self.assertFalse(resp.has_tool_calls)
        self.assertNotIn("do not expose this", resp.text)
        self.assertNotIn("sig-1", resp.text)

        req = sdk.interactions.calls[0]
        self.assertEqual(req["model"], "gemini-4-hydrogen")
        self.assertEqual(req["generation_config"], {"thinking_level": "medium"})
        self.assertEqual(req["system_instruction"], prompt)
        self.assertEqual(req["timeout"], 60.0)
        self.assertTrue(req["store"])
        self.assertNotIn("previous_interaction_id", req)
        self.assertEqual(len(req["tools"]), 3)

    def test_timeout_units_http_options_ms_and_interactions_create_seconds(self) -> None:
        fake_secret = "test-placeholder-timeout-key"
        with patch.dict(os.environ, {"GEMINI_API_KEY": fake_secret}, clear=True), patch(
            "google.genai.Client"
        ) as mock_client_cls:
            stub_sdk = _StubSDKClient(
                [_interaction("int-t", [_model_output_step("OK")], output_text="OK")]
            )
            mock_client_cls.return_value = stub_sdk
            client = GeminiInteractionsClient.from_env(timeout_seconds=45.5)

            http_opts = mock_client_cls.call_args.kwargs["http_options"]
            self.assertIsInstance(http_opts, genai_types.HttpOptions)
            self.assertEqual(http_opts.timeout, 45500)

            client.generate(
                messages=[ChatMessage(role="user", content="Ping")],
                tool_schemas=[],
                session_id="sess-timeout-units",
            )
            req = stub_sdk.interactions.calls[0]
            self.assertEqual(req["timeout"], 45.5)
            self.assertNotIn("tools", req)

        # Verify actual httpx2 Request extensions set by google-genai Client with HttpOptions(timeout=60000)
        captured_requests: list[httpx.Request] = []

        class _CaptureTransport(httpx.BaseTransport):
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                captured_requests.append(request)
                return httpx.Response(
                    200,
                    json={
                        "id": "int-http-1",
                        "status": "completed",
                        "steps": [{"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
                    },
                )

        from google import genai as real_genai

        mock_http = httpx.Client(transport=_CaptureTransport())
        sdk_real = real_genai.Client(
            api_key=fake_secret,
            http_options=genai_types.HttpOptions(timeout=60000, httpx_client=mock_http),
        )
        live_shaped_client = GeminiInteractionsClient(
            sdk_client=sdk_real,
            request_timeout_seconds=60.0,
            retry_delay_seconds=0.0,
        )
        resp = live_shaped_client.generate(
            messages=[ChatMessage(role="user", content="Hello")],
            tool_schemas=[],
            session_id="sess-real-sdk",
        )
        self.assertEqual(resp.text, "OK")
        self.assertEqual(len(captured_requests), 1)
        self.assertEqual(
            captured_requests[0].extensions["timeout"],
            {"connect": 60.0, "read": 60.0, "write": 60.0, "pool": 60.0},
        )

        with self.assertRaises(ValueError):
            GeminiInteractionsClient.from_env(timeout_seconds=0)
        with self.assertRaises(ValueError):
            GeminiInteractionsClient.from_env(timeout_seconds=-5)
        with self.assertRaises(ValueError):
            GeminiInteractionsClient.from_env(timeout_seconds=True)  # type: ignore[arg-type]

    def test_single_and_multi_function_calls_deltas_and_agent_execution(self) -> None:
        sdk = _StubSDKClient(
            [
                # Round 1: single function_call
                _interaction(
                    "int-1",
                    [
                        _thought_step("need search"),
                        _function_call_step(
                            "fc-search-1",
                            "search_availability",
                            {
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                                "max_nightly_budget_inr": 6000,
                            },
                        ),
                    ],
                    status="requires_action",
                ),
                # Round 2: multiple function_calls in one response
                _interaction(
                    "int-2",
                    [
                        _thought_step("quote and policy"),
                        _function_call_step(
                            "fc-quote-101",
                            "calculate_quote",
                            {
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        _function_call_step(
                            "fc-policy-101",
                            "get_cancellation_policy",
                            {
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                    ],
                    status="requires_action",
                ),
                # Round 3: final response
                _interaction(
                    "int-3",
                    [_model_output_step("Palm Grove Stay total is INR 10,280.")],
                    output_text="Palm Grove Stay total is INR 10,280.",
                ),
                # Turn 2: follow-up question
                _interaction(
                    "int-4",
                    [_model_output_step("Free cancellation until 2027-01-09 18:00 Asia/Kolkata.")],
                    output_text="Free cancellation until 2027-01-09 18:00 Asia/Kolkata.",
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            session = SessionState(session_id="sess-multi")
            logger = ToolExecutionLogger(session_id=session.session_id, log_dir=Path(tmp_dir))
            executor = ToolExecutor(session=session, logger=logger)
            client = GeminiInteractionsClient(sdk_client=sdk, retry_delay_seconds=0.0)
            agent = TravelAgent(
                llm_client=client,
                session=session,
                tool_executor=executor,
                config=AgentConfig(),
            )

            turn1 = agent.run_turn(
                "Find a hotel in Goa 12-14 Jan 2027 for 2 adults under INR 6,000 per night."
            )
            turn2 = agent.run_turn("Can I cancel Palm Grove Stay?")

        self.assertEqual(len(turn1.verified_recommendations), 1)
        self.assertEqual(turn1.verified_recommendations[0].quote["total_inr"], 10280)
        self.assertIn("10,280", turn1.response_text)
        self.assertIn("2027-01-09 18:00 Asia/Kolkata", turn2.response_text)

        # Verify no automatic SDK tool execution: our ToolExecutor ran the 3 mock_tools calls.
        self.assertEqual(len(logger.records), 3)

        calls = sdk.interactions.calls
        self.assertEqual(len(calls), 4)

        # Call 1: initial user input, no previous_interaction_id
        self.assertEqual(
            calls[0]["input"],
            "Find a hotel in Goa 12-14 Jan 2027 for 2 adults under INR 6,000 per night.",
        )
        self.assertNotIn("previous_interaction_id", calls[0])

        # Call 2: previous_interaction_id="int-1", delta has ONLY search function_result matched to fc-search-1
        self.assertEqual(calls[1]["previous_interaction_id"], "int-1")
        self.assertEqual(len(calls[1]["input"]), 1)
        self.assertEqual(calls[1]["input"][0]["type"], "function_result")
        self.assertEqual(calls[1]["input"][0]["call_id"], "fc-search-1")
        self.assertEqual(calls[1]["input"][0]["name"], "search_availability")
        self.assertFalse(calls[1]["input"][0]["is_error"])

        # Call 3: previous_interaction_id="int-2", delta has ONLY the 2 new function_results (no duplicate search result)
        self.assertEqual(calls[2]["previous_interaction_id"], "int-2")
        self.assertEqual([item["call_id"] for item in calls[2]["input"]], ["fc-quote-101", "fc-policy-101"])
        self.assertEqual(
            [item["name"] for item in calls[2]["input"]],
            ["calculate_quote", "get_cancellation_policy"],
        )

        # Call 4 (Turn 2): previous_interaction_id="int-3", delta has ONLY Turn 2 user message (no old tool results)
        self.assertEqual(calls[3]["previous_interaction_id"], "int-3")
        self.assertEqual(calls[3]["input"], "Can I cancel Palm Grove Stay?")

    def test_duplicate_provider_call_ids_map_results_by_original_id(self) -> None:
        sdk = _StubSDKClient(
            [
                _interaction(
                    "int-dup-1",
                    [
                        _function_call_step(
                            "dup-id",
                            "search_availability",
                            {
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        _function_call_step(
                            "dup-id",
                            "search_availability",
                            {
                                "destination": "Jaipur",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                    ],
                ),
                _interaction("int-dup-2", [_model_output_step("Done.")], output_text="Done."),
            ]
        )
        session = SessionState(session_id="sess-dup")
        client = GeminiInteractionsClient(sdk_client=sdk, retry_delay_seconds=0.0)
        agent = TravelAgent(
            llm_client=client,
            session=session,
            tool_executor=ToolExecutor(session=session),
        )
        agent.run_turn("Compare Goa and Jaipur.")

        sent_results = sdk.interactions.calls[1]["input"]
        self.assertEqual(len(sent_results), 2)
        self.assertEqual([r["call_id"] for r in sent_results], ["dup-id", "dup-id"])
        # Internal call_ids stored on ToolResults are distinct despite identical provider call_id
        self.assertEqual(sent_results[0]["result"]["call_id"], "dup-id")
        self.assertNotEqual(sent_results[1]["result"]["call_id"], "dup-id")
        self.assertEqual(sent_results[1]["result"]["data"]["results"][0]["hotel_id"], "JAI-101")

    def test_multiple_independent_sessions_do_not_mix_interaction_ids(self) -> None:
        sdk = _StubSDKClient(
            [
                _interaction("int-s1-1", [_model_output_step("S1 reply")], output_text="S1 reply"),
                _interaction("int-s2-1", [_model_output_step("S2 reply")], output_text="S2 reply"),
                _interaction("int-s1-2", [_model_output_step("S1 follow-up")], output_text="S1 follow-up"),
            ]
        )
        client = GeminiInteractionsClient(sdk_client=sdk, retry_delay_seconds=0.0)

        s1_msgs = [ChatMessage(role="user", content="Session 1 turn 1")]
        s2_msgs = [ChatMessage(role="user", content="Session 2 turn 1")]

        client.generate(s1_msgs, get_tool_schemas(), "sys", session_id="session-1")
        client.generate(s2_msgs, get_tool_schemas(), "sys", session_id="session-2")

        s1_msgs.extend(
            [
                ChatMessage(role="assistant", content="S1 reply"),
                ChatMessage(role="user", content="Session 1 turn 2"),
            ]
        )
        client.generate(s1_msgs, get_tool_schemas(), "sys", session_id="session-1")

        self.assertNotIn("previous_interaction_id", sdk.interactions.calls[0])
        self.assertNotIn("previous_interaction_id", sdk.interactions.calls[1])
        self.assertEqual(sdk.interactions.calls[2]["previous_interaction_id"], "int-s1-1")
        self.assertEqual(sdk.interactions.calls[2]["input"], "Session 1 turn 2")
        self.assertEqual(client.get_interaction_id("session-1"), "int-s1-2")
        self.assertEqual(client.get_interaction_id("session-2"), "int-s2-1")

    def test_provider_errors_retry_rules_and_no_credential_leakage(self) -> None:
        fake_key = "test-secret-placeholder-value"
        cases = [
            (
                genai_errors.ClientError(401, {"error": {"status": "UNAUTHENTICATED", "message": f"bad key {fake_key}"}}),
                GeminiAuthenticationError,
                1,
            ),
            (
                genai_errors.ClientError(403, {"error": {"status": "PERMISSION_DENIED", "message": "forbidden"}}),
                GeminiPermissionError,
                1,
            ),
            (
                genai_errors.ClientError(400, {"error": {"status": "INVALID_ARGUMENT", "message": "bad req"}}),
                GeminiInvalidRequestError,
                1,
            ),
            (
                genai_errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}}),
                GeminiRateLimitError,
                2,
            ),
            (
                genai_errors.ServerError(503, {"error": {"status": "UNAVAILABLE", "message": "busy"}}),
                GeminiServiceError,
                2,
            ),
            (
                TimeoutError("read timed out"),
                GeminiTimeoutError,
                1,
            ),
        ]

        for exc, expected_cls, expected_attempts in cases:
            with self.subTest(expected_cls=expected_cls.__name__):
                sdk = _StubSDKClient([exc, exc])
                client = GeminiInteractionsClient(sdk_client=sdk, retry_delay_seconds=0.0)
                with self.assertRaises(expected_cls) as ctx:
                    client.generate(
                        [ChatMessage(role="user", content="Hi")],
                        get_tool_schemas(),
                        "sys",
                        session_id="err-sess",
                    )
                self.assertEqual(len(sdk.interactions.calls), expected_attempts)
                self.assertNotIn(fake_key, str(ctx.exception))
                self.assertIsNone(client.get_interaction_id("err-sess"))

        # Transient 429 recovers on second attempt
        sdk_recover = _StubSDKClient(
            [
                genai_errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "busy"}}),
                _interaction("int-ok", [_model_output_step("Recovered")], output_text="Recovered"),
            ]
        )
        recover_client = GeminiInteractionsClient(sdk_client=sdk_recover, retry_delay_seconds=0.0)
        resp = recover_client.generate(
            [ChatMessage(role="user", content="Hi")],
            get_tool_schemas(),
            "sys",
            session_id="rec-sess",
        )
        self.assertEqual(resp.text, "Recovered")
        self.assertEqual(len(sdk_recover.interactions.calls), 2)

        # Interactions API exception classes from google.genai._interactions_errors
        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")

        def _http_resp(code: int, text: str = "error") -> httpx.Response:
            return httpx.Response(code, request=req, text=text)

        interactions_cases = [
            (
                interactions_errors.APITimeoutError(request=req),
                GeminiTimeoutError,
                "PROVIDER_TIMEOUT",
                None,
                1,
            ),
            (
                interactions_errors.APIConnectionError(message=f"conn failed {fake_key}", request=req),
                GeminiServiceError,
                "PROVIDER_CONNECTION_ERROR",
                None,
                1,
            ),
            (
                interactions_errors.BadRequestError(
                    f"<html>400 {fake_key}</html>", response=_http_resp(400), body="<html>400</html>"
                ),
                GeminiInvalidRequestError,
                "INVALID_PROVIDER_REQUEST",
                400,
                1,
            ),
            (
                interactions_errors.AuthenticationError(
                    f"bad key {fake_key}", response=_http_resp(401), body={"error": "unauth"}
                ),
                GeminiAuthenticationError,
                "AUTH_FAILED",
                401,
                1,
            ),
            (
                interactions_errors.PermissionDeniedError(
                    "forbidden", response=_http_resp(403), body={"error": "forbidden"}
                ),
                GeminiPermissionError,
                "PERMISSION_DENIED",
                403,
                1,
            ),
            (
                interactions_errors.RateLimitError(
                    "quota exceeded", response=_http_resp(429), body={"error": "quota"}
                ),
                GeminiRateLimitError,
                "RATE_LIMITED",
                429,
                2,
            ),
            (
                interactions_errors.InternalServerError(
                    "upstream 503", response=_http_resp(503), body={"error": "unavailable"}
                ),
                GeminiServiceError,
                "PROVIDER_UNAVAILABLE",
                503,
                2,
            ),
            (
                interactions_errors.InternalServerError(
                    "gateway timeout 504", response=_http_resp(504), body={"error": "timeout"}
                ),
                GeminiTimeoutError,
                "PROVIDER_TIMEOUT",
                504,
                1,
            ),
            (
                interactions_errors.APIStatusError(
                    "teapot", response=_http_resp(418), body={"error": "other"}
                ),
                GeminiInvalidRequestError,
                "INVALID_PROVIDER_REQUEST",
                418,
                1,
            ),
            (
                interactions_errors.APIResponseValidationError(_http_resp(200), body="not-json"),
                GeminiResponseError,
                "INVALID_RESPONSE_SCHEMA",
                200,
                1,
            ),
            (
                RuntimeError(f"boom {fake_key}"),
                GeminiResponseError,
                "UNEXPECTED_PROVIDER_ERROR",
                None,
                1,
            ),
        ]

        for exc, expected_cls, expected_code, expected_status, expected_attempts in interactions_cases:
            with self.subTest(exc_type=type(exc).__name__, expected_status=expected_status):
                sdk = _StubSDKClient([exc, exc])
                client = GeminiInteractionsClient(sdk_client=sdk, retry_delay_seconds=0.0)
                with self.assertRaises(expected_cls) as ctx:
                    client.generate(
                        [ChatMessage(role="user", content="Hi")],
                        get_tool_schemas(),
                        "sys",
                        session_id="ie-err-sess",
                    )
                self.assertEqual(len(sdk.interactions.calls), expected_attempts)
                self.assertEqual(ctx.exception.code, expected_code)
                self.assertEqual(ctx.exception.status_code, expected_status)
                self.assertNotIn(fake_key, str(ctx.exception))
                self.assertNotIn("<html>", str(ctx.exception))
                self.assertIsNone(client.get_interaction_id("ie-err-sess"))

        # Malformed / failed response raises GeminiResponseError
        for bad_resp in (
            None,
            _interaction("", [_model_output_step("no id")]),
            _interaction("int-fail", [], status="failed"),
            _interaction("int-bad-fc", [_function_call_step("", "search_availability", {})]),
        ):
            sdk_bad = _StubSDKClient([bad_resp])
            bad_client = GeminiInteractionsClient(sdk_client=sdk_bad, retry_delay_seconds=0.0)
            with self.assertRaises(GeminiResponseError):
                bad_client.generate(
                    [ChatMessage(role="user", content="Hi")],
                    get_tool_schemas(),
                    "sys",
                    session_id="bad-sess",
                )


if __name__ == "__main__":
    unittest.main()
