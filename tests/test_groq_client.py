"""Unit tests for GroqChatClient using mocked groq SDK responses."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import groq
import httpx

from travel_assistant.agent import AgentConfig, TravelAgent, load_system_prompt
from travel_assistant.groq_client import (
    DEFAULT_GROQ_TEMPERATURE,
    DEFAULT_GROQ_TIMEOUT_SECONDS,
    GROQ_MODEL_ID,
    GroqAuthenticationError,
    GroqChatClient,
    GroqConfigurationError,
    GroqInvalidRequestError,
    GroqPermissionError,
    GroqRateLimitError,
    GroqResponseError,
    GroqServiceError,
    GroqTimeoutError,
    to_groq_tool_declarations,
)
from travel_assistant.llm_client import ChatMessage, ToolCall, ToolResult
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor
from travel_assistant.tool_schemas import ALLOWED_TOOL_NAMES, get_tool_schemas


def _tool_call_obj(call_id: str, name: str, arguments: object) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _completion(
    *,
    content: str | None = "",
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str = "stop",
    reasoning: str | None = None,
) -> SimpleNamespace:
    msg = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning=reasoning,
    )
    return SimpleNamespace(
        id="chatcmpl-test-1",
        choices=[SimpleNamespace(index=0, message=msg, finish_reason=finish_reason)],
    )


class _StubCompletionsResource:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._outcomes:
            raise AssertionError("Unexpected extra chat.completions.create() call.")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _StubGroqSDKClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.chat = SimpleNamespace(completions=_StubCompletionsResource(outcomes))


class TestGroqClient(unittest.TestCase):
    def test_from_env_initialisation_missing_key_and_model_selection(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(GroqConfigurationError) as ctx:
                GroqChatClient.from_env()
            self.assertEqual(ctx.exception.code, "MISSING_API_KEY")
            self.assertIn("GROQ_API_KEY", ctx.exception.message)

        with patch.dict(os.environ, {"GROQ_API_KEY": "   "}, clear=True):
            with self.assertRaises(GroqConfigurationError):
                GroqChatClient.from_env()

        fake_key = "gsk-test-placeholder-not-real"
        with patch.dict(os.environ, {"GROQ_API_KEY": fake_key}, clear=True), patch(
            "groq.Groq"
        ) as mock_groq_cls:
            mock_groq_cls.return_value = _StubGroqSDKClient([])
            client = GroqChatClient.from_env()
            self.assertEqual(client.model, GROQ_MODEL_ID)
            self.assertEqual(client.temperature, DEFAULT_GROQ_TEMPERATURE)
            self.assertEqual(client.request_timeout_seconds, DEFAULT_GROQ_TIMEOUT_SECONDS)
            mock_groq_cls.assert_called_once_with(
                api_key=fake_key,
                max_retries=0,
                timeout=DEFAULT_GROQ_TIMEOUT_SECONDS,
            )

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": fake_key, "GROQ_MODEL": "   "},
            clear=True,
        ), patch("groq.Groq") as mock_groq_cls:
            mock_groq_cls.return_value = _StubGroqSDKClient([])
            blank_model_client = GroqChatClient.from_env()
            self.assertEqual(blank_model_client.model, GROQ_MODEL_ID)

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": fake_key, "GROQ_MODEL": "openai/gpt-oss-20b"},
            clear=True,
        ), patch("groq.Groq") as mock_groq_cls:
            mock_groq_cls.return_value = _StubGroqSDKClient([])
            env_model_client = GroqChatClient.from_env()
            self.assertEqual(env_model_client.model, "openai/gpt-oss-20b")
            explicit_client = GroqChatClient.from_env(model="openai/gpt-oss-120b")
            self.assertEqual(explicit_client.model, "openai/gpt-oss-120b")

    def test_tool_schema_conversion_and_allowlist(self) -> None:
        declarations = to_groq_tool_declarations(get_tool_schemas())
        self.assertEqual(
            [d["function"]["name"] for d in declarations],
            list(ALLOWED_TOOL_NAMES),
        )
        for decl in declarations:
            self.assertEqual(decl["type"], "function")
            params = decl["function"]["parameters"]
            self.assertIs(params["additionalProperties"], False)
            self.assertIn("required", params)
        search_props = declarations[0]["function"]["parameters"]["properties"]
        self.assertIn("max_nightly_budget_inr", search_props)
        self.assertEqual(search_props["max_nightly_budget_inr"]["exclusiveMinimum"], 0)

        with self.assertRaises(GroqInvalidRequestError):
            to_groq_tool_declarations([{"name": "browser_search", "parameters": {}}])

    def test_system_user_assistant_mapping_hides_reasoning_and_omits_empty_tools(self) -> None:
        sdk = _StubGroqSDKClient(
            [
                _completion(
                    content="GROQ_ADAPTER_OK",
                    reasoning="private chain of thought must not leak",
                    finish_reason="stop",
                )
            ]
        )
        client = GroqChatClient(sdk_client=sdk, retry_delay_seconds=0.0)
        prompt = load_system_prompt()
        resp = client.generate(
            messages=[ChatMessage(role="user", content="Reply with exactly: GROQ_ADAPTER_OK")],
            tool_schemas=[],
            system_prompt=prompt,
            session_id="groq-text-only",
        )
        self.assertEqual(resp.text, "GROQ_ADAPTER_OK")
        self.assertFalse(resp.has_tool_calls)
        self.assertNotIn("private chain of thought", resp.text)

        req = sdk.chat.completions.calls[0]
        self.assertEqual(req["model"], GROQ_MODEL_ID)
        self.assertEqual(req["messages"][0], {"role": "system", "content": prompt})
        self.assertEqual(req["messages"][1], {"role": "user", "content": "Reply with exactly: GROQ_ADAPTER_OK"})
        self.assertNotIn("tools", req)
        self.assertNotIn("previous_interaction_id", req)

    def test_sequential_tool_calls_full_history_multiturn_and_session_isolation(self) -> None:
        sdk = _StubGroqSDKClient(
            [
                # Round 1: search_availability
                _completion(
                    content="",
                    tool_calls=[
                        _tool_call_obj(
                            "call_search_1",
                            "search_availability",
                            json.dumps(
                                {
                                    "destination": "Goa",
                                    "check_in": "2027-01-12",
                                    "check_out": "2027-01-14",
                                    "adults": 2,
                                    "max_nightly_budget_inr": 6000,
                                }
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 2: calculate_quote
                _completion(
                    content=None,
                    tool_calls=[
                        _tool_call_obj(
                            "call_quote_101",
                            "calculate_quote",
                            json.dumps(
                                {
                                    "hotel_id": "GOA-101",
                                    "rate_id": "GOA-101-FLEX",
                                    "check_in": "2027-01-12",
                                    "check_out": "2027-01-14",
                                    "adults": 2,
                                }
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 3: get_cancellation_policy
                _completion(
                    content=None,
                    tool_calls=[
                        _tool_call_obj(
                            "call_policy_101",
                            "get_cancellation_policy",
                            json.dumps(
                                {
                                    "hotel_id": "GOA-101",
                                    "rate_id": "GOA-101-FLEX",
                                    "check_in": "2027-01-12",
                                }
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 4: final answer
                _completion(
                    content="Palm Grove Stay total is INR 10,280. Free cancellation until 2027-01-09 18:00 Asia/Kolkata.",
                    finish_reason="stop",
                ),
                # Turn 2: follow-up on same session
                _completion(
                    content="Yes, that nightly budget of INR 6,000 is before taxes and fees.",
                    finish_reason="stop",
                ),
                # Independent Session 2
                _completion(
                    content="Where would you like to stay and on what dates?",
                    finish_reason="stop",
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            s1 = SessionState(session_id="groq-sess-1")
            logger1 = ToolExecutionLogger(session_id=s1.session_id, log_dir=Path(tmp_dir))
            exec1 = ToolExecutor(session=s1, logger=logger1)
            client = GroqChatClient(sdk_client=sdk, retry_delay_seconds=0.0)
            agent1 = TravelAgent(
                llm_client=client,
                session=s1,
                tool_executor=exec1,
                config=AgentConfig(),
            )

            turn1 = agent1.run_turn(
                "Find a hotel in Goa 12-14 Jan 2027 for 2 adults under INR 6,000 per night."
            )
            turn2 = agent1.run_turn("Is that budget before taxes?")

            # Independent session 2
            s2 = SessionState(session_id="groq-sess-2")
            agent2 = TravelAgent(
                llm_client=client,
                session=s2,
                tool_executor=ToolExecutor(session=s2),
                config=AgentConfig(),
            )
            turn_s2 = agent2.run_turn("Find me a hotel.")

        self.assertEqual(len(turn1.verified_recommendations), 1)
        self.assertEqual(turn1.verified_recommendations[0].quote["total_inr"], 10280)
        self.assertIn("10,280", turn1.response_text)
        self.assertIn("before taxes and fees", turn2.response_text)
        self.assertIn("Where would you like to stay", turn_s2.response_text)

        # ToolExecutor executed the 3 tools locally (no automatic SDK execution)
        self.assertEqual([r["tool_name"] for r in logger1.records], [
            "search_availability",
            "calculate_quote",
            "get_cancellation_policy",
        ])

        calls = sdk.chat.completions.calls
        self.assertEqual(len(calls), 6)
        self.assertIs(calls[0]["parallel_tool_calls"], False)
        self.assertEqual(calls[0]["tool_choice"], "auto")

        # Call 2 includes system + user + assistant(tool_call) + tool(tool_result)
        msgs_call2 = calls[1]["messages"]
        self.assertEqual([m["role"] for m in msgs_call2], ["system", "user", "assistant", "tool"])
        self.assertEqual(msgs_call2[2]["tool_calls"][0]["id"], "call_search_1")
        self.assertEqual(msgs_call2[3]["tool_call_id"], "call_search_1")
        self.assertEqual(msgs_call2[3]["name"], "search_availability")
        tool_payload = json.loads(msgs_call2[3]["content"])
        self.assertTrue(tool_payload["ok"])
        self.assertEqual(tool_payload["data"]["raw_result_count"], 3)

        # Turn 2 includes full conversation history of Session 1
        msgs_turn2 = calls[4]["messages"]
        self.assertEqual(msgs_turn2[-2]["role"], "assistant")
        self.assertEqual(msgs_turn2[-1], {"role": "user", "content": "Is that budget before taxes?"})

        # Session 2 call has ONLY system + Session 2's single user message (no Session 1 leakage)
        msgs_s2 = calls[5]["messages"]
        self.assertEqual([m["role"] for m in msgs_s2], ["system", "user"])
        self.assertEqual(msgs_s2[1]["content"], "Find me a hotel.")

    def test_unexpected_multiple_tool_calls_and_duplicate_provider_ids(self) -> None:
        sdk = _StubGroqSDKClient(
            [
                _completion(
                    content="Checking both cities.",
                    tool_calls=[
                        _tool_call_obj(
                            "dup-groq-id",
                            "search_availability",
                            json.dumps(
                                {
                                    "destination": "Goa",
                                    "check_in": "2027-01-12",
                                    "check_out": "2027-01-14",
                                    "adults": 2,
                                }
                            ),
                        ),
                        _tool_call_obj(
                            "dup-groq-id",
                            "search_availability",
                            json.dumps(
                                {
                                    "destination": "Jaipur",
                                    "check_in": "2027-01-12",
                                    "check_out": "2027-01-14",
                                    "adults": 2,
                                }
                            ),
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
                _completion(content="Checked Goa and Jaipur.", finish_reason="stop"),
            ]
        )
        session = SessionState(session_id="groq-dup")
        client = GroqChatClient(sdk_client=sdk, retry_delay_seconds=0.0)
        agent = TravelAgent(
            llm_client=client,
            session=session,
            tool_executor=ToolExecutor(session=session),
        )
        res = agent.run_turn("Compare Goa and Jaipur.")
        self.assertEqual(res.response_text, "Checked Goa and Jaipur.")
        self.assertEqual(len(res.tool_results), 2)

        sent_msgs = sdk.chat.completions.calls[1]["messages"]
        assistant_msg = sent_msgs[2]
        self.assertEqual(assistant_msg["content"], "Checking both cities.")
        self.assertEqual(
            [tc["id"] for tc in assistant_msg["tool_calls"]],
            ["dup-groq-id", "dup-groq-id"],
        )
        tool_msgs = [m for m in sent_msgs if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["dup-groq-id", "dup-groq-id"])
        self.assertEqual(json.loads(tool_msgs[0]["content"])["data"]["results"][0]["hotel_id"], "GOA-101")
        self.assertEqual(json.loads(tool_msgs[1]["content"])["data"]["results"][0]["hotel_id"], "JAI-101")

    def test_malformed_tool_arguments_and_bad_responses(self) -> None:
        bad_completions = [
            None,
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(message=None)]),
            _completion(tool_calls=[_tool_call_obj("", "search_availability", "{}")]),
            _completion(tool_calls=[_tool_call_obj("c1", "", "{}")]),
            _completion(tool_calls=[_tool_call_obj("c1", "search_availability", "{not-json")]),
            _completion(tool_calls=[_tool_call_obj("c1", "search_availability", "[1, 2, 3]")]),
            _completion(tool_calls=[_tool_call_obj("c1", "search_availability", 12345)]),
        ]
        for comp in bad_completions:
            with self.subTest(comp=comp):
                sdk = _StubGroqSDKClient([comp])
                client = GroqChatClient(sdk_client=sdk, retry_delay_seconds=0.0)
                with self.assertRaises(GroqResponseError):
                    client.generate(
                        [ChatMessage(role="user", content="Hi")],
                        get_tool_schemas(),
                        "sys",
                    )

        # Missing tool_result on role="tool" message
        sdk_missing_tr = _StubGroqSDKClient([])
        client_tr = GroqChatClient(sdk_client=sdk_missing_tr, retry_delay_seconds=0.0)
        with self.assertRaises(GroqInvalidRequestError):
            client_tr.generate(
                [ChatMessage(role="tool", content="{}")],
                get_tool_schemas(),
                "sys",
            )

    def test_provider_errors_retry_rules_and_no_credential_leakage(self) -> None:
        fake_key = "gsk-secret-placeholder-never-leak"
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

        def _resp(code: int) -> httpx.Response:
            return httpx.Response(code, request=req, text=f"error {fake_key}")

        cases = [
            (
                groq.AuthenticationError(f"bad key {fake_key}", response=_resp(401), body={"error": "unauth"}),
                GroqAuthenticationError,
                "AUTH_FAILED",
                401,
                1,
            ),
            (
                groq.PermissionDeniedError("forbidden", response=_resp(403), body={"error": "forbidden"}),
                GroqPermissionError,
                "PERMISSION_DENIED",
                403,
                1,
            ),
            (
                groq.BadRequestError(f"bad req {fake_key}", response=_resp(400), body={"error": "bad"}),
                GroqInvalidRequestError,
                "INVALID_PROVIDER_REQUEST",
                400,
                1,
            ),
            (
                groq.NotFoundError("model missing", response=_resp(404), body={"error": "not_found"}),
                GroqInvalidRequestError,
                "MODEL_NOT_FOUND",
                404,
                1,
            ),
            (
                groq.RateLimitError("quota", response=_resp(429), body={"error": "rate_limit"}),
                GroqRateLimitError,
                "RATE_LIMITED",
                429,
                2,
            ),
            (
                groq.InternalServerError("busy", response=_resp(503), body={"error": "unavailable"}),
                GroqServiceError,
                "PROVIDER_UNAVAILABLE",
                503,
                2,
            ),
            (
                groq.InternalServerError("gateway timeout", response=_resp(504), body={"error": "timeout"}),
                GroqTimeoutError,
                "PROVIDER_TIMEOUT",
                504,
                1,
            ),
            (
                groq.APITimeoutError(request=req),
                GroqTimeoutError,
                "PROVIDER_TIMEOUT",
                None,
                1,
            ),
            (
                groq.APIConnectionError(request=req),
                GroqServiceError,
                "PROVIDER_CONNECTION_ERROR",
                None,
                1,
            ),
            (
                TimeoutError("socket timed out"),
                GroqTimeoutError,
                "PROVIDER_TIMEOUT",
                None,
                1,
            ),
            (
                RuntimeError(f"unexpected {fake_key}"),
                GroqResponseError,
                "UNEXPECTED_PROVIDER_ERROR",
                None,
                1,
            ),
        ]

        for exc, expected_cls, expected_code, expected_status, expected_attempts in cases:
            with self.subTest(exc_type=type(exc).__name__, expected_status=expected_status):
                sdk = _StubGroqSDKClient([exc, exc])
                client = GroqChatClient(sdk_client=sdk, retry_delay_seconds=0.0)
                with self.assertRaises(expected_cls) as ctx:
                    client.generate(
                        [ChatMessage(role="user", content="Hi")],
                        get_tool_schemas(),
                        "sys",
                        session_id="groq-err",
                    )
                self.assertEqual(len(sdk.chat.completions.calls), expected_attempts)
                self.assertEqual(ctx.exception.code, expected_code)
                self.assertEqual(ctx.exception.status_code, expected_status)
                self.assertNotIn(fake_key, str(ctx.exception))

        # Bounded transient recovery on 429
        sdk_recover = _StubGroqSDKClient(
            [
                groq.RateLimitError("busy", response=_resp(429), body={"error": "rate_limit"}),
                _completion(content="Recovered cleanly.", finish_reason="stop"),
            ]
        )
        recover_client = GroqChatClient(sdk_client=sdk_recover, retry_delay_seconds=0.0)
        resp = recover_client.generate([ChatMessage(role="user", content="Hi")], get_tool_schemas(), "sys")
        self.assertEqual(resp.text, "Recovered cleanly.")
        self.assertEqual(len(sdk_recover.chat.completions.calls), 2)

        # Honors bounded Retry-After header on 429 when retry_delay_seconds > 0
        resp_with_retry_after = httpx.Response(
            429, request=req, headers={"Retry-After": "999"}, text="rate limited"
        )
        sdk_ra = _StubGroqSDKClient(
            [
                groq.RateLimitError("busy", response=resp_with_retry_after, body={"error": "rate_limit"}),
                _completion(content="Recovered after wait.", finish_reason="stop"),
            ]
        )
        ra_client = GroqChatClient(sdk_client=sdk_ra, retry_delay_seconds=0.5)
        with patch("travel_assistant.groq_client.time.sleep") as mock_sleep:
            resp_ra = ra_client.generate([ChatMessage(role="user", content="Hi")], get_tool_schemas(), "sys")
        self.assertEqual(resp_ra.text, "Recovered after wait.")
        mock_sleep.assert_called_once_with(60.0)


if __name__ == "__main__":
    unittest.main()
