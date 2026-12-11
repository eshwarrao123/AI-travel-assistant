"""Execute the five Phase 3 live Groq scenarios and save structured evidence artifacts.

Usage:
    python scripts/run_scenarios.py
    python scripts/run_scenarios.py --scenarios 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402
from travel_assistant.llm_client import ChatMessage, ProviderError  # noqa: E402


@dataclass(frozen=True)
class ScenarioSpec:
    number: int
    slug: str
    name: str
    user_messages: tuple[str, ...]
    env_overrides: dict[str, str] | None = None


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        number=1,
        slug="scenario_01_complete_goa",
        name="Scenario 1 — Complete Goa Request",
        user_messages=(
            "Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night. "
            "Tell me the total price and whether I can cancel.",
        ),
    ),
    ScenarioSpec(
        number=2,
        slug="scenario_02_missing_dates",
        name="Scenario 2 — Missing Information and Follow-up",
        user_messages=(
            "Find a hotel in Goa for two adults.",
            "12 to 14 January 2027.",
        ),
    ),
    ScenarioSpec(
        number=3,
        slug="scenario_03_invalid_dates",
        name="Scenario 3 — Invalid Dates (Check-out Before Check-in)",
        user_messages=(
            "Find a hotel in Goa for two adults from 15 January 2027 to 12 January 2027.",
        ),
    ),
    ScenarioSpec(
        number=4,
        slug="scenario_04_no_budget_match",
        name="Scenario 4 — No Matching Budget Option",
        user_messages=(
            "Find a hotel in Goa for two adults from 12 to 14 January 2027, under INR 3,000 per night.",
        ),
    ),
    ScenarioSpec(
        number=5,
        slug="scenario_05_quote_timeout",
        name="Scenario 5 — Simulated Quote-Tool Timeout",
        user_messages=(
            "Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night. "
            "Tell me the total price and whether I can cancel.",
        ),
        env_overrides={"TRAVEL_MOCK_FAIL_TOOL": "calculate_quote"},
    ),
)


def _serialize_message(msg: ChatMessage) -> dict[str, Any]:
    item: dict[str, Any] = {
        "role": msg.role,
        "content": msg.content,
    }
    if msg.tool_calls:
        item["tool_calls"] = [
            {
                "call_id": tc.call_id,
                "original_call_id": tc.original_call_id,
                "name": tc.name,
                "arguments": tc.arguments,
            }
            for tc in msg.tool_calls
        ]
    if msg.tool_result is not None:
        item["tool_result"] = msg.tool_result.to_payload()
    return item


def run_single_scenario(spec: ScenarioSpec) -> dict[str, Any]:
    """Run one scenario using the real Groq-backed TravelAgent and save artifacts."""
    conv_path = PROJECT_ROOT / "artifacts" / "conversations" / f"{spec.slug}.json"
    log_path = PROJECT_ROOT / "artifacts" / "tool_logs" / f"{spec.slug}.jsonl"
    conv_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    previous_env: dict[str, str | None] = {}
    if spec.env_overrides:
        for key, value in spec.env_overrides.items():
            previous_env[key] = os.environ.get(key)
            os.environ[key] = value

    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    session_id = f"{spec.slug}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    agent = app.build_live_agent(
        provider="groq",
        log_file=log_path,
        session_id=session_id,
        overwrite_log=True,
    )

    turns_data: list[dict[str, Any]] = []
    outcome = "completed"
    error_info: dict[str, Any] | None = None

    try:
        for turn_index, user_msg in enumerate(spec.user_messages, start=1):
            turn_start = time.perf_counter()
            result = agent.run_turn(user_msg)
            turn_elapsed = round(time.perf_counter() - turn_start, 3)
            turns_data.append(
                {
                    "turn_number": turn_index,
                    "user_message": user_msg,
                    "assistant_response": result.response_text,
                    "rounds_used": result.rounds_used,
                    "hit_execution_limit": result.hit_execution_limit,
                    "elapsed_seconds": turn_elapsed,
                    "validation_error": result.validation_error,
                    "tool_results": [
                        {
                            "call_id": tr.call_id,
                            "original_call_id": tr.original_call_id,
                            "tool_name": tr.tool_name,
                            "ok": tr.ok,
                            "attempts": tr.attempts,
                            "error_code": tr.error_code,
                            "error_message": tr.error_message,
                            "data": tr.data,
                        }
                        for tr in result.tool_results
                    ],
                }
            )
    except ProviderError as exc:
        outcome = "provider_error"
        error_info = {
            "exception_class": type(exc).__name__,
            "code": exc.code,
            "status_code": exc.status_code,
            "message": exc.message,
        }
    finally:
        for key, prev_val in previous_env.items():
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val

    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")

    completed_at = datetime.now(timezone.utc).isoformat()
    total_elapsed = round(time.perf_counter() - wall_start, 3)

    payload: dict[str, Any] = {
        "scenario_number": spec.number,
        "scenario_slug": spec.slug,
        "scenario_name": spec.name,
        "provider": getattr(agent.llm_client, "provider_name", "groq"),
        "model": getattr(agent.llm_client, "model", "openai/gpt-oss-120b"),
        "session_id": agent.session.session_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "elapsed_seconds": total_elapsed,
        "outcome": outcome,
        "error": error_info,
        "retained_session_state": {
            "destination": agent.session.destination,
            "check_in": agent.session.check_in,
            "check_out": agent.session.check_out,
            "adults": agent.session.adults,
            "nightly_budget_inr": agent.session.nightly_budget_inr,
        },
        "turns": turns_data,
        "messages": [_serialize_message(m) for m in agent.session.messages],
        "verified_recommendations": [
            asdict(rec) for rec in agent.session.get_verified_recommendations()
        ],
        "tool_log_path": str(log_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "tool_log_record_count": len(agent.tool_executor.logger.records),
    }

    conv_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live Phase 3 scenarios using GroqChatClient.")
    parser.add_argument(
        "--scenarios",
        type=int,
        nargs="*",
        default=[1, 2, 3, 4, 5],
        help="Scenario numbers to run (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=15.0,
        help="Optional pause between scenarios to respect Groq free-tier TPM limits.",
    )
    args = parser.parse_args(argv)

    selected = [s for s in SCENARIOS if s.number in set(args.scenarios)]
    if not selected:
        print("No matching scenarios selected.")
        return 1

    # Ensure process does not accidentally carry stale AI_PROVIDER/TRAVEL_MOCK_FAIL_TOOL
    os.environ.pop("TRAVEL_MOCK_FAIL_TOOL", None)

    all_ok = True
    for idx, spec in enumerate(selected):
        if idx > 0 and args.pause_seconds > 0:
            time.sleep(args.pause_seconds)
        summary = run_single_scenario(spec)
        print(
            f"[Scenario {spec.number}] outcome={summary['outcome']} "
            f"turns={len(summary['turns'])} "
            f"tool_records={summary['tool_log_record_count']} "
            f"verified={len(summary['verified_recommendations'])} "
            f"elapsed={summary['elapsed_seconds']}s"
        )
        if summary["outcome"] != "completed":
            all_ok = False
            print(f"  error={summary['error']}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
