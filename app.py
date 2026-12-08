"""Phase 1 CLI entry point for the AI Travel Assistant.

Note: No live LLM provider is connected in Phase 1. Automated tests and
demonstration mode use FakeLLMClient (a deterministic scripted test double).
Live LLM provider integration and interactive chat will be wired in Phase 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from travel_assistant.agent import TravelAgent
from travel_assistant.llm_client import AssistantResponse, FakeLLMClient, ToolCall
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.output import format_session_summary
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor


def build_phase1_demo_agent(log_dir: Path | None = None) -> TravelAgent:
    """Construct a deterministic Phase 1 demonstration agent using FakeLLMClient."""
    session = SessionState(session_id="phase1-demo-scenario1")
    logger = ToolExecutionLogger(
        session_id=session.session_id,
        log_dir=log_dir or Path("artifacts/tool_logs"),
    )
    executor = ToolExecutor(session=session, logger=logger)

    def _scripted_final_step(_messages, _schemas):
        return AssistantResponse(
            text=(
                "Demo summary (scripted FakeLLMClient, not a live LLM):\n\n"
                + format_session_summary(session)
            )
        )

    fake_llm = FakeLLMClient(
        script=[
            AssistantResponse(
                tool_calls=[
                    ToolCall(
                        call_id="call-search-1",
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
                        call_id="call-quote-101",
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
                        call_id="call-policy-101",
                        name="get_cancellation_policy",
                        arguments={
                            "hotel_id": "GOA-101",
                            "rate_id": "GOA-101-FLEX",
                            "check_in": "2027-01-12",
                        },
                    ),
                    ToolCall(
                        call_id="call-quote-103",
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
                        call_id="call-policy-103",
                        name="get_cancellation_policy",
                        arguments={
                            "hotel_id": "GOA-103",
                            "rate_id": "GOA-103-SAVER",
                            "check_in": "2027-01-12",
                        },
                    ),
                ]
            ),
            _scripted_final_step,
        ]
    )
    return TravelAgent(llm_client=fake_llm, session=session, tool_executor=executor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AI Travel Assistant CLI (Phase 1 deterministic runtime; live LLM in Phase 2)."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the scripted Phase 1 Scenario 1 demonstration with FakeLLMClient.",
    )
    args = parser.parse_args(argv)

    if not args.demo:
        print(
            "AI Travel Assistant (Phase 1 Core Engine)\n"
            "No live LLM provider is connected yet; live CLI chat will be completed in Phase 2.\n"
            "Run `python app.py --demo` for a scripted FakeLLMClient demonstration, or\n"
            "run `python -m unittest discover -s tests -v` to execute the test suite."
        )
        return 0

    agent = build_phase1_demo_agent()
    result = agent.run_turn(
        "Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night. "
        "Tell me the total price and whether I can cancel."
    )
    print(result.response_text)
    print(f"\nVerified recommendations count: {len(result.verified_recommendations)}")
    if agent.tool_executor.logger.log_path is not None:
        print(f"Tool execution log written to: {agent.tool_executor.logger.log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
