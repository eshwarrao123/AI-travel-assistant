"""End-to-end TravelAgent loop tests using FakeLLMClient and real mock_tools."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
from scripts import run_scenarios
from travel_assistant.agent import AgentConfig, TravelAgent
from travel_assistant.llm_client import AssistantResponse, ChatMessage, FakeLLMClient, ToolCall
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.output import format_session_summary
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor


def _assert_valid_tool_pairing(testcase: unittest.TestCase, messages: list[ChatMessage]) -> None:
    """Verify every assistant tool_call is immediately followed 1-to-1 by matching tool results."""
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        if msg.role == "assistant" and msg.tool_calls:
            expected_ids = [tc.call_id for tc in msg.tool_calls]
            testcase.assertEqual(len(expected_ids), len(set(expected_ids)))
            for offset, expected_id in enumerate(expected_ids, start=1):
                testcase.assertLess(idx + offset, len(messages))
                tool_msg = messages[idx + offset]
                testcase.assertEqual(tool_msg.role, "tool")
                testcase.assertIsNotNone(tool_msg.tool_result)
                assert tool_msg.tool_result is not None
                testcase.assertEqual(tool_msg.tool_result.call_id, expected_id)
                payload = json.loads(tool_msg.content)
                testcase.assertEqual(payload["call_id"], expected_id)
            idx += 1 + len(expected_ids)
            continue
        idx += 1


class TestTravelAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.log_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_agent(self, script, config: AgentConfig | None = None):
        session = SessionState(session_id="test-agent")
        logger = ToolExecutionLogger(session_id=session.session_id, log_dir=self.log_dir)
        executor = ToolExecutor(session=session, logger=logger)
        llm = FakeLLMClient(script=script)
        agent = TravelAgent(llm_client=llm, session=session, tool_executor=executor, config=config)
        return agent, session, logger, llm

    def test_scenario_1_complete_request(self) -> None:
        agent, session, logger, llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                                "max_nightly_budget_inr": 6000,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c2",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="c3",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="c4",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="c5",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                            },
                        ),
                    ]
                ),
                lambda _msgs, _schemas: AssistantResponse(text=format_session_summary(session)),
            ]
        )

        result = agent.run_turn(
            "Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night."
        )
        self.assertFalse(result.hit_execution_limit)
        self.assertEqual(result.rounds_used, 3)
        self.assertEqual(len(result.tool_results), 5)
        self.assertEqual([v.hotel_id for v in result.verified_recommendations], ["GOA-101", "GOA-103"])
        self.assertIn("10,280", result.response_text)
        self.assertIn("8,712", result.response_text)
        self.assertEqual(len(llm.recorded_requests), 3)
        self.assertEqual(len(logger.records), 5)

    def test_scenario_2_missing_information_and_followup(self) -> None:
        session = SessionState(session_id="test-agent-s2")
        logger = ToolExecutionLogger(session_id=session.session_id, log_dir=self.log_dir)
        executor = ToolExecutor(session=session, logger=logger)
        llm = FakeLLMClient(
            script=[
                AssistantResponse(text="What are your check-in and check-out dates?"),
                lambda _msgs, _schemas: AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c1",
                            name="search_availability",
                            arguments={
                                "destination": session.destination,
                                "check_in": session.check_in,
                                "check_out": session.check_out,
                                "adults": session.adults,
                            },
                        )
                    ]
                ),
                AssistantResponse(text="Found 3 available hotels in Goa for 2 adults."),
            ]
        )
        agent = TravelAgent(llm_client=llm, session=session, tool_executor=executor)

        session.update_preferences(destination="Goa", adults=2)
        turn1 = agent.run_turn("Find a hotel in Goa for two adults.")
        self.assertEqual(turn1.response_text, "What are your check-in and check-out dates?")
        self.assertEqual(turn1.tool_results, [])

        session.update_preferences(check_in="2027-01-12", check_out="2027-01-14")
        turn2 = agent.run_turn("12 to 14 January 2027.")
        self.assertEqual(session.destination, "Goa")
        self.assertEqual(session.adults, 2)
        self.assertEqual(len(turn2.tool_results), 1)
        self.assertTrue(turn2.tool_results[0].ok)
        assert turn2.tool_results[0].data is not None
        self.assertEqual(turn2.tool_results[0].data["raw_result_count"], 3)

    def test_scenario_3_invalid_dates_no_retry(self) -> None:
        # 1) Explicit Scenario 3 invalid date range is rejected deterministically by Python BEFORE LLM or tools run.
        agent_pre, _session_pre, logger_pre, llm_pre = self._build_agent(
            script=[AssistantResponse(text="Should never be reached")]
        )
        res_pre = agent_pre.run_turn(
            "Find a hotel in Goa for two adults from 15 January 2027 to 12 January 2027."
        )
        self.assertEqual(llm_pre.recorded_requests, [])
        self.assertEqual(res_pre.rounds_used, 0)
        self.assertEqual(res_pre.tool_results, [])
        self.assertEqual(len(logger_pre.records), 0)
        assert res_pre.validation_error is not None
        self.assertEqual(res_pre.validation_error["source"], "python_deterministic_prevalidation")
        self.assertEqual(res_pre.validation_error["code"], "INVALID_STAY")
        self.assertEqual(res_pre.validation_error["parsed_check_in"], "2027-01-15")
        self.assertEqual(res_pre.validation_error["parsed_check_out"], "2027-01-12")
        self.assertIn("after check-in", res_pre.response_text)

        # 2) Valid explicit dates still reach the LLM normally.
        agent_valid, _sess_v, _logger_v, llm_v = self._build_agent(
            script=[AssistantResponse(text="Proceeded to LLM cleanly.")]
        )
        res_valid = agent_valid.run_turn("Find a hotel in Goa from 12 to 14 January 2027 for 2 adults.")
        self.assertEqual(len(llm_v.recorded_requests), 1)
        self.assertIsNone(res_valid.validation_error)
        self.assertEqual(res_valid.response_text, "Proceeded to LLM cleanly.")

        # 3) Ambiguous date wording reaches the LLM, and ToolExecutor still enforces INVALID_STAY with 0 retries.
        agent, _session, logger, llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-14",
                                "check_out": "2027-01-12",
                                "adults": 2,
                            },
                        )
                    ]
                ),
                lambda msgs, _schemas: AssistantResponse(
                    text=json.loads(msgs[-1].content)["error"]["message"]
                ),
            ]
        )
        res = agent.run_turn("Find a hotel in Goa for those dates for 2 adults.")
        self.assertEqual(len(llm.recorded_requests), 2)
        self.assertEqual(res.tool_results[0].attempts, 1)
        self.assertEqual(res.tool_results[0].error_code, "INVALID_STAY")
        self.assertIn("after check-in", res.response_text)
        self.assertEqual(len(logger.records), 1)

    def test_scenario_3_runner_records_deterministic_python_validation(self) -> None:
        fake_llm = FakeLLMClient(script=[AssistantResponse(text="Should not be called")])
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            spec = run_scenarios.SCENARIOS[2]  # Scenario 3
            with patch.object(run_scenarios, "PROJECT_ROOT", tmp_root), patch.object(
                app,
                "create_live_llm_client",
                return_value=fake_llm,
            ):
                payload = run_scenarios.run_single_scenario(spec)

            self.assertEqual(fake_llm.recorded_requests, [])
            self.assertEqual(payload["outcome"], "completed")
            self.assertEqual(payload["tool_log_record_count"], 0)
            self.assertEqual(payload["turns"][0]["rounds_used"], 0)
            self.assertEqual(payload["turns"][0]["tool_results"], [])
            verr = payload["turns"][0]["validation_error"]
            assert verr is not None
            self.assertEqual(verr["code"], "INVALID_STAY")
            self.assertEqual(verr["parsed_check_in"], "2027-01-15")
            self.assertEqual(verr["parsed_check_out"], "2027-01-12")
            log_file = tmp_root / "artifacts" / "tool_logs" / f"{spec.slug}.jsonl"
            self.assertTrue(log_file.is_file())
            self.assertEqual(log_file.read_text(encoding="utf-8"), "")

    def test_scenario_4_no_budget_qualified_option(self) -> None:
        agent, _session, _logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                                "max_nightly_budget_inr": 3000,
                            },
                        )
                    ]
                ),
                lambda msgs, _schemas: AssistantResponse(
                    text=(
                        f"Found {json.loads(msgs[-1].content)['data']['raw_result_count']} hotels "
                        "in Goa, but none meet your INR 3,000 per night budget."
                    )
                ),
            ]
        )
        res = agent.run_turn("Goa, 12-14 Jan 2027, 2 adults, under INR 3,000 per night.")
        self.assertTrue(res.tool_results[0].ok)
        self.assertEqual(res.verified_recommendations, [])
        self.assertIn("Found 3 hotels", res.response_text)
        self.assertIn("none meet your INR 3,000", res.response_text)

    def test_scenario_5_simulated_quote_timeout_no_fabricated_quote(self) -> None:
        agent, session, logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                                "max_nightly_budget_inr": 6000,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="c2",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    text="Unable to retrieve price quote at this time. Please try again."
                ),
            ]
        )
        with patch.dict(os.environ, {"TRAVEL_MOCK_FAIL_TOOL": "calculate_quote"}):
            res = agent.run_turn("Quote Palm Grove Stay in Goa 12-14 Jan 2027 for 2 adults.")

        quote_result = res.tool_results[1]
        self.assertFalse(quote_result.ok)
        self.assertEqual(quote_result.error_code, "UPSTREAM_TIMEOUT")
        self.assertEqual(quote_result.attempts, 2)
        self.assertEqual(res.verified_recommendations, [])
        self.assertIn("Unable to retrieve price quote", res.response_text)
        self.assertIsNone(session.candidates[("GOA-101", "GOA-101-FLEX")].quote)
        self.assertEqual(
            len([r for r in logger.records if r["tool_name"] == "calculate_quote"]), 2
        )

    def test_agent_stops_at_configured_execution_limit(self) -> None:
        looping_step = AssistantResponse(
            tool_calls=[
                ToolCall(
                    call_id="c-loop",
                    name="search_availability",
                    arguments={
                        "destination": "Goa",
                        "check_in": "2027-01-12",
                        "check_out": "2027-01-14",
                        "adults": 2,
                    },
                )
            ]
        )
        agent, _session, _logger, _llm = self._build_agent(
            script=[looping_step, looping_step, looping_step],
            config=AgentConfig(max_tool_rounds=2, max_tool_calls=5),
        )
        res = agent.run_turn("Search forever.")
        self.assertTrue(res.hit_execution_limit)
        self.assertEqual(res.rounds_used, 2)
        self.assertEqual(len(res.tool_results), 2)
        self.assertIn("maximum number of tool rounds", res.response_text)

        # Also test max_tool_calls cap within a round
        many_calls_step = AssistantResponse(
            tool_calls=[
                ToolCall(
                    call_id=f"c-{i}",
                    name="search_availability",
                    arguments={
                        "destination": "Goa",
                        "check_in": "2027-01-12",
                        "check_out": "2027-01-14",
                        "adults": 2,
                    },
                )
                for i in range(4)
            ]
        )
        agent2, s2, _l2, _llm2 = self._build_agent(
            script=[many_calls_step],
            config=AgentConfig(max_tool_rounds=4, max_tool_calls=2),
        )
        res2 = agent2.run_turn("Too many calls.")
        self.assertTrue(res2.hit_execution_limit)
        self.assertEqual(len(res2.tool_results), 2)
        self.assertIn("tool execution limit", res2.response_text)
        _assert_valid_tool_pairing(self, s2.messages)
        tool_msgs = [m for m in s2.messages if m.role == "tool"]
        self.assertEqual(len(tool_msgs), 4)
        self.assertEqual(
            [m.tool_result.error_code for m in tool_msgs[2:]],
            ["TOOL_CALL_LIMIT_REACHED", "TOOL_CALL_LIMIT_REACHED"],
        )
        self.assertEqual(s2.messages[-1].role, "assistant")

    def test_three_calls_mixed_text_and_multiple_rounds_preserve_order(self) -> None:
        agent, session, _logger, llm = self._build_agent(
            script=[
                AssistantResponse(
                    text="Searching Goa options now.",
                    tool_calls=[
                        ToolCall(
                            call_id="c-search",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                                "max_nightly_budget_inr": 6000,
                            },
                        )
                    ],
                ),
                AssistantResponse(
                    text="Fetching quotes and policy.",
                    tool_calls=[
                        ToolCall(
                            call_id="c-q1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="c-p1",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="c-q2",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                    ],
                ),
                AssistantResponse(text="Done."),
            ]
        )
        res = agent.run_turn("Goa 12-14 Jan 2027 for 2 adults under 6000.")
        self.assertFalse(res.hit_execution_limit)
        self.assertEqual(res.rounds_used, 3)
        self.assertEqual([r.call_id for r in res.tool_results], ["c-search", "c-q1", "c-p1", "c-q2"])
        _assert_valid_tool_pairing(self, session.messages)
        self.assertEqual(session.messages[1].content, "Searching Goa options now.")
        self.assertEqual(session.messages[3].content, "Fetching quotes and policy.")
        self.assertEqual([m.role for m in session.messages], [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "tool",
            "tool",
            "assistant",
        ])
        self.assertEqual(len(llm.recorded_requests), 3)

    def test_missing_and_duplicate_call_ids_and_malformed_arguments(self) -> None:
        agent, session, _logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(call_id="", name="search_availability", arguments="not-a-dict"),
                        ToolCall(call_id="dup", name="search_availability", arguments=None),
                        ToolCall(
                            call_id="dup",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                    ]
                ),
                AssistantResponse(text="Handled malformed calls safely."),
            ]
        )
        res = agent.run_turn("Test protocol edge cases.")
        self.assertEqual(len(res.tool_results), 3)
        self.assertFalse(res.tool_results[0].ok)
        self.assertEqual(res.tool_results[0].error_code, "INVALID_ARGUMENTS")
        self.assertFalse(res.tool_results[1].ok)
        self.assertEqual(res.tool_results[1].error_code, "INVALID_ARGUMENTS")
        self.assertTrue(res.tool_results[2].ok)
        _assert_valid_tool_pairing(self, session.messages)

    def test_tool_schema_isolation_across_rounds(self) -> None:
        def mutating_step(_msgs, tool_schemas):
            tool_schemas[0].pop("parameters", None)
            return AssistantResponse(
                tool_calls=[
                    ToolCall(
                        call_id="c1",
                        name="search_availability",
                        arguments={
                            "destination": "Goa",
                            "check_in": "2027-01-12",
                            "check_out": "2027-01-14",
                            "adults": 2,
                        },
                    )
                ]
            )

        agent, _session, _logger, llm = self._build_agent(
            script=[mutating_step, AssistantResponse(text="OK")]
        )
        agent.run_turn("Check schema isolation.")
        self.assertIn("parameters", llm.recorded_requests[1]["tool_schemas"][0])

    def test_tool_call_limit_prevents_subsequent_round_execution(self) -> None:
        step = AssistantResponse(
            tool_calls=[
                ToolCall(
                    call_id="c1",
                    name="search_availability",
                    arguments={
                        "destination": "Goa",
                        "check_in": "2027-01-12",
                        "check_out": "2027-01-14",
                        "adults": 2,
                    },
                ),
                ToolCall(
                    call_id="c2",
                    name="search_availability",
                    arguments={
                        "destination": "Jaipur",
                        "check_in": "2027-01-12",
                        "check_out": "2027-01-14",
                        "adults": 2,
                    },
                ),
            ]
        )
        agent, _session, _logger, llm = self._build_agent(
            script=[step, step],
            config=AgentConfig(max_tool_rounds=4, max_tool_calls=1),
        )
        res = agent.run_turn("Stop after one call.")
        self.assertTrue(res.hit_execution_limit)
        self.assertEqual(len(llm.recorded_requests), 1)
        self.assertEqual(len(res.tool_results), 1)

    def test_session_unique_call_ids_and_provider_id_mapping_across_turns(self) -> None:
        agent, session, _logger, _llm = self._build_agent(
            script=[
                # Turn 1, round 1: missing ID + valid unique ID + duplicate within batch
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="prov_valid_1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="prov_valid_1",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                    ]
                ),
                # Turn 1, round 2: another call before stopping
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="prov_valid_2",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        )
                    ]
                ),
                AssistantResponse(text="Turn 1 done."),
                # Turn 2: missing ID and duplicate ID from Turn 1
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="prov_valid_1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                    ]
                ),
                AssistantResponse(text="Turn 2 done."),
            ]
        )

        r1 = agent.run_turn("Check Goa hotels and quotes.")
        r2 = agent.run_turn("Check policy and requote.")
        self.assertEqual(r1.rounds_used, 3)
        self.assertEqual(r2.rounds_used, 2)
        _assert_valid_tool_pairing(self, session.messages)

        all_assistant_calls = [
            tc
            for msg in session.messages
            if msg.role == "assistant" and msg.tool_calls
            for tc in msg.tool_calls
        ]
        all_internal_ids = [tc.call_id for tc in all_assistant_calls]
        # Every internal ID is unique across the entire multi-turn session
        self.assertEqual(len(all_internal_ids), 6)
        self.assertEqual(len(set(all_internal_ids)), 6)

        # Missing IDs in Turn 1 vs Turn 2 got distinct IDs and original_call_id=None
        self.assertNotEqual(all_assistant_calls[0].call_id, all_assistant_calls[4].call_id)
        self.assertIsNone(all_assistant_calls[0].original_call_id)
        self.assertIsNone(all_assistant_calls[4].original_call_id)
        self.assertIsNone(session.get_original_call_id(all_assistant_calls[0].call_id))

        # Valid unique provider IDs preserved verbatim
        self.assertEqual(all_assistant_calls[1].call_id, "prov_valid_1")
        self.assertEqual(all_assistant_calls[1].original_call_id, "prov_valid_1")
        self.assertEqual(all_assistant_calls[3].call_id, "prov_valid_2")
        self.assertEqual(all_assistant_calls[3].original_call_id, "prov_valid_2")

        # Duplicate provider IDs within batch (idx 2) and across turns (idx 5) retain original ID
        self.assertNotEqual(all_assistant_calls[2].call_id, "prov_valid_1")
        self.assertEqual(all_assistant_calls[2].original_call_id, "prov_valid_1")
        self.assertNotEqual(all_assistant_calls[5].call_id, "prov_valid_1")
        self.assertEqual(all_assistant_calls[5].original_call_id, "prov_valid_1")
        self.assertEqual(session.get_original_call_id(all_assistant_calls[2].call_id), "prov_valid_1")

        # Every ToolResult maps back accurately to its assistant ToolCall and result data
        tool_results = [m.tool_result for m in session.messages if m.role == "tool"]
        assert all(tr is not None for tr in tool_results)
        for tc, tr in zip(all_assistant_calls, tool_results):
            assert tr is not None
            self.assertEqual(tr.call_id, tc.call_id)
            self.assertEqual(tr.original_call_id, tc.original_call_id)
            self.assertEqual(tr.tool_name, tc.name)
        self.assertEqual(tool_results[1].data["hotel_id"], "GOA-101")
        self.assertEqual(tool_results[2].data["timezone"], "Asia/Kolkata")
        self.assertEqual(tool_results[3].data["hotel_id"], "GOA-103")


class TestPerHotelVerificationAndProvenance(unittest.TestCase):
    """Phase 3.3 regression tests enforcing per-(hotel_id, rate_id) verification."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.log_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_agent(self, script, config: AgentConfig | None = None):
        session = SessionState(session_id="test-p33")
        logger = ToolExecutionLogger(session_id=session.session_id, log_dir=self.log_dir)
        executor = ToolExecutor(session=session, logger=logger)
        llm = FakeLLMClient(script=script)
        agent = TravelAgent(llm_client=llm, session=session, tool_executor=executor, config=config)
        return agent, session, logger, llm

    def test_1_missing_third_cancellation_policy_cannot_present_verified_or_borrow_policy(
        self,
    ) -> None:
        # Three Goa hotels (no budget cap -> all 3 qualify), 3 quotes, only 2 policies;
        # LLM attempts to claim all 3 have free cancellation.
        agent, session, _logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="s1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="q1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="p1",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="q2",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-102",
                                "rate_id": "GOA-102-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="p2",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-102",
                                "rate_id": "GOA-102-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="q3",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        ),
                    ]
                ),
                AssistantResponse(
                    text="All three hotels, including Old Quarter Rooms, offer free cancellation until 9 Jan 2027."
                ),
            ]
        )

        result = agent.run_turn("Find hotels in Goa for 2 adults 12-15 Jan 2027.")
        self.assertEqual([c.hotel_id for c in result.verified_recommendations], ["GOA-101", "GOA-102"])
        self.assertIsNone(session.candidates[("GOA-103", "GOA-103-SAVER")].policy)
        self.assertNotIn("All three hotels", result.response_text)
        self.assertIn("Old Quarter Rooms (Goa) [quoted]", result.response_text)
        self.assertIn("Cancellation policy: Not retrieved / unavailable", result.response_text)

    def test_1b_bounded_verification_nudge_requests_missing_policy_within_limits(self) -> None:
        # With request_missing_verification=True, agent requests missing GOA-103 policy once.
        agent, session, _logger, llm = self._build_agent(
            config=AgentConfig(request_missing_verification=True, max_tool_rounds=6, max_tool_calls=10),
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="s1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="q1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="p1",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="q3",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        ),
                    ]
                ),
                AssistantResponse(text="Premature summary skipping GOA-103 policy."),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="p3",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                            },
                        )
                    ]
                ),
                lambda _msgs, _schemas: AssistantResponse(text=format_session_summary(session)),
            ],
        )

        result = agent.run_turn("Find hotels in Goa 12-15 Jan 2027 for 2 adults.")
        self.assertEqual([c.hotel_id for c in result.verified_recommendations], ["GOA-101", "GOA-103"])
        self.assertEqual(result.rounds_used, 5)
        self.assertFalse(result.hit_execution_limit)
        self.assertIn("GOA-103", llm.recorded_requests[3]["messages"][-1].content)
        self.assertIn("Non-refundable", result.response_text)

    def test_2_policy_cross_contamination_blocked_across_hotel_rate_pairs(self) -> None:
        session = SessionState(session_id="test-cross-contam")
        session.record_search_result(
            destination="Goa",
            check_in="2027-01-12",
            check_out="2027-01-15",
            adults=2,
            raw_results=[
                {
                    "hotel_id": "GOA-101",
                    "rate_id": "GOA-101-FLEX",
                    "name": "Palm Grove Stay",
                    "destination": "Goa",
                    "nightly_rate_inr": 4500,
                    "max_adults": 2,
                },
                {
                    "hotel_id": "GOA-103",
                    "rate_id": "GOA-103-SAVER",
                    "name": "Old Quarter Rooms",
                    "destination": "Goa",
                    "nightly_rate_inr": 3800,
                    "max_adults": 2,
                },
            ],
        )
        # Store legitimate flexible policy for GOA-101
        session.record_policy_success(
            "GOA-101",
            "GOA-101-FLEX",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "free_cancellation_deadline": "2027-01-09T18:00:00+05:30",
            },
        )
        # Attempt to attach GOA-101's policy payload onto GOA-103 must be rejected
        session.record_policy_success(
            "GOA-103",
            "GOA-103-SAVER",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "free_cancellation_deadline": "2027-01-09T18:00:00+05:30",
            },
        )
        rec_101 = session.candidates[("GOA-101", "GOA-101-FLEX")]
        rec_103 = session.candidates[("GOA-103", "GOA-103-SAVER")]
        self.assertIsNotNone(rec_101.policy)
        self.assertIsNone(rec_103.policy)
        self.assertIsNotNone(rec_103.policy_error)
        self.assertEqual(rec_103.policy_error["code"], "PROVENANCE_ERROR")
        self.assertEqual(session.get_verified_recommendations(), [])

    def test_3_non_refundable_policy_preserved_in_final_result(self) -> None:
        agent, session, _logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="s1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                                "max_nightly_budget_inr": 4000,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="q3",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-15",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="p3",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-103",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                            },
                        ),
                    ]
                ),
                lambda _msgs, _schemas: AssistantResponse(text=format_session_summary(session)),
            ]
        )

        result = agent.run_turn("Find a hotel in Goa 12-15 Jan 2027 for 2 adults under INR 4000.")
        self.assertEqual([c.hotel_id for c in result.verified_recommendations], ["GOA-103"])
        rec = result.verified_recommendations[0]
        assert rec.policy is not None
        self.assertIsNone(rec.policy["free_cancellation_deadline"])
        self.assertIn("Non-refundable", result.response_text)

    def test_4_policy_execution_failure_prevents_fabricated_deadline(self) -> None:
        agent, session, logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="s1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                                "max_nightly_budget_inr": 5000,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="q1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        ToolCall(
                            call_id="p1",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                    ]
                ),
                # LLM hallucinates a cancellation deadline despite tool failure
                AssistantResponse(
                    text="Palm Grove Stay offers free cancellation until 9 January 2027 at 18:00."
                ),
            ]
        )

        with patch.dict(os.environ, {"TRAVEL_MOCK_FAIL_TOOL": "get_cancellation_policy"}):
            result = agent.run_turn("Check Palm Grove Stay in Goa 12-14 Jan 2027 for 2 adults.")

        self.assertEqual(result.verified_recommendations, [])
        rec = session.candidates[("GOA-101", "GOA-101-FLEX")]
        self.assertIsNotNone(rec.quote)
        self.assertIsNone(rec.policy)
        self.assertIsNotNone(rec.policy_error)
        self.assertEqual(rec.policy_error["code"], "UPSTREAM_TIMEOUT")
        self.assertNotIn("free cancellation until 9 January 2027", result.response_text)
        self.assertIn("Cancellation policy unavailable (UPSTREAM_TIMEOUT)", result.response_text)
        self.assertEqual(
            len([r for r in logger.records if r["tool_name"] == "get_cancellation_policy"]), 2
        )

    def test_5_exact_hotel_and_rate_id_matching_required_for_policy_and_quote(self) -> None:
        agent, session, _logger, _llm = self._build_agent(
            script=[
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="s1",
                            name="search_availability",
                            arguments={
                                "destination": "Goa",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        )
                    ]
                ),
                AssistantResponse(
                    tool_calls=[
                        ToolCall(
                            call_id="q1",
                            name="calculate_quote",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                                "check_out": "2027-01-14",
                                "adults": 2,
                            },
                        ),
                        # Mismatched hotel_id / rate_id pair must fail provenance
                        ToolCall(
                            call_id="p_mismatch",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-103-SAVER",
                                "check_in": "2027-01-12",
                            },
                        ),
                        ToolCall(
                            call_id="p1",
                            name="get_cancellation_policy",
                            arguments={
                                "hotel_id": "GOA-101",
                                "rate_id": "GOA-101-FLEX",
                                "check_in": "2027-01-12",
                            },
                        ),
                    ]
                ),
                lambda _msgs, _schemas: AssistantResponse(text=format_session_summary(session)),
            ]
        )

        result = agent.run_turn("Goa 12-14 Jan 2027 for 2 adults.")
        mismatch_res = result.tool_results[2]
        self.assertFalse(mismatch_res.ok)
        self.assertEqual(mismatch_res.error_code, "PROVENANCE_ERROR")

        verified = result.verified_recommendations
        self.assertEqual(len(verified), 1)
        rec = verified[0]
        assert rec.quote is not None and rec.policy is not None
        self.assertEqual((rec.hotel_id, rec.rate_id), ("GOA-101", "GOA-101-FLEX"))
        self.assertEqual(rec.quote["hotel_id"], rec.policy["hotel_id"])
        self.assertEqual(rec.quote["rate_id"], rec.policy["rate_id"])


if __name__ == "__main__":
    unittest.main()
