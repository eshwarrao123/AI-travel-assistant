"""CLI entry point for the AI Travel Assistant.

- Default interactive mode (`python app.py`): connects to Groq (`openai/gpt-oss-120b` by default)
  or Google Gemini (`gemini-4-hydrogen`) selected via `AI_PROVIDER` (`groq` default, or `gemini`).
- Offline demonstration mode (`python app.py --demo`): uses `FakeLLMClient` without
  requiring an API key.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from travel_assistant.agent import AgentConfig, TravelAgent, load_system_prompt
from travel_assistant.gemini_client import GEMINI_MODEL_ID, GeminiInteractionsClient
from travel_assistant.groq_client import GROQ_MODEL_ID, GroqChatClient
from travel_assistant.llm_client import (
    AssistantResponse,
    FakeLLMClient,
    LLMClient,
    ProviderConfigurationError,
    ProviderError,
    ToolCall,
)
from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.output import format_session_summary
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DOTENV_PATH = PROJECT_ROOT / ".env"
PROVIDER_ENV_VAR = "AI_PROVIDER"
DEFAULT_PROVIDER = "groq"
SUPPORTED_PROVIDERS = ("groq", "gemini")


def load_local_env(dotenv_path: Path | None = None) -> bool:
    """Load project-local .env without overriding existing OS environment variables."""
    target = dotenv_path if dotenv_path is not None else DEFAULT_DOTENV_PATH
    if not target.is_file():
        return False
    return bool(load_dotenv(dotenv_path=target, override=False))


def resolve_provider(provider: str | None = None) -> str:
    """Resolve active LLM provider from explicit argument or AI_PROVIDER (defaults to groq)."""
    raw = provider if provider is not None else os.environ.get(PROVIDER_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_PROVIDER
    normalized = raw.strip().casefold()
    if normalized not in SUPPORTED_PROVIDERS:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise ProviderConfigurationError(
            "UNSUPPORTED_PROVIDER",
            f"Unsupported {PROVIDER_ENV_VAR}={raw.strip()!r}. Supported providers: {supported}.",
        )
    return normalized


def create_live_llm_client(provider: str | None = None) -> LLMClient:
    """Load .env if present and construct the configured live LLMClient adapter."""
    load_local_env()
    selected = resolve_provider(provider)
    if selected == "groq":
        return GroqChatClient.from_env()
    return GeminiInteractionsClient.from_env()


def _build_session_logger(
    *,
    session_prefix: str,
    log_dir: Path | None = None,
    log_file: Path | None = None,
    session_id: str | None = None,
    overwrite_log: bool = False,
) -> tuple[SessionState, ToolExecutionLogger]:
    if session_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        session_id = f"{session_prefix}-{stamp}-{uuid4().hex[:6]}"
    session = SessionState(session_id=session_id)
    logger = ToolExecutionLogger(
        session_id=session.session_id,
        log_dir=None if log_file is not None else (log_dir or Path("artifacts/tool_logs")),
        log_file=log_file,
        overwrite=overwrite_log,
    )
    return session, logger


def build_phase1_demo_agent(
    log_dir: Path | None = None,
    log_file: Path | None = None,
    session_id: str | None = None,
    overwrite_log: bool = False,
) -> TravelAgent:
    """Construct a deterministic demonstration agent using FakeLLMClient (no API key required)."""
    session, logger = _build_session_logger(
        session_prefix="phase1-demo-scenario1",
        log_dir=log_dir,
        log_file=log_file,
        session_id=session_id,
        overwrite_log=overwrite_log,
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


def build_live_agent(
    *,
    llm_client: LLMClient | None = None,
    provider: str | None = None,
    log_dir: Path | None = None,
    log_file: Path | None = None,
    session_id: str | None = None,
    overwrite_log: bool = False,
) -> TravelAgent:
    """Construct an interactive TravelAgent wired to the configured live LLM provider."""
    client: LLMClient = llm_client if llm_client is not None else create_live_llm_client(provider=provider)
    provider_label = getattr(client, "provider_name", "live")
    session, logger = _build_session_logger(
        session_prefix=f"{provider_label}-session",
        log_dir=log_dir,
        log_file=log_file,
        session_id=session_id,
        overwrite_log=overwrite_log,
    )
    executor = ToolExecutor(session=session, logger=logger)
    config = AgentConfig(
        system_prompt=load_system_prompt(),
        request_missing_verification=True,
    )
    return TravelAgent(llm_client=client, session=session, tool_executor=executor, config=config)


def run_interactive_cli(
    agent: TravelAgent,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run the conversational CLI loop until the user exits or sends EOF/Ctrl+C."""
    active_provider = getattr(agent.llm_client, "provider_name", DEFAULT_PROVIDER)
    default_model = GROQ_MODEL_ID if active_provider == "groq" else GEMINI_MODEL_ID
    active_model = getattr(agent.llm_client, "model", default_model)
    output_fn(
        f"AI Travel Assistant (provider: {active_provider}, model: {active_model})\n"
        f"Session ID: {agent.session.session_id}\n"
        "Type your hotel search request, or type 'exit' / 'quit' to end.\n"
    )
    while True:
        try:
            user_text = input_fn("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            output_fn("\nSession ended.")
            break

        if not user_text:
            continue
        if user_text.casefold() in {"exit", "quit"}:
            output_fn("Session ended.")
            break

        try:
            result = agent.run_turn(user_text)
        except ProviderError as exc:
            output_fn(f"\nAssistant error ({exc.code}): {exc.message}\n")
            continue
        output_fn(f"\nAssistant: {result.response_text}\n")

    if agent.tool_executor.logger.log_path is not None and agent.tool_executor.logger.records:
        output_fn(f"Tool execution log written to: {agent.tool_executor.logger.log_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AI Travel Assistant CLI (Groq default / Gemini alternative; --demo for offline mode)."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the offline scripted Scenario 1 demonstration with FakeLLMClient (no API key required).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional explicit JSONL output path (defaults to a unique per-run file in artifacts/tool_logs/).",
    )
    parser.add_argument(
        "--overwrite-log",
        action="store_true",
        help="Explicitly overwrite --log-file instead of appending (ignored when using unique per-run filenames).",
    )
    args = parser.parse_args(argv)

    if args.demo:
        agent = build_phase1_demo_agent(
            log_file=args.log_file,
            overwrite_log=args.overwrite_log,
        )
        result = agent.run_turn(
            "Find a hotel in Goa for two adults from 12-14 January 2027, under INR 6,000 per night. "
            "Tell me the total price and whether I can cancel."
        )
        print(result.response_text)
        print(f"\nVerified recommendations count: {len(result.verified_recommendations)}")
        if agent.tool_executor.logger.log_path is not None:
            print(f"Tool execution log written to: {agent.tool_executor.logger.log_path}")
        return 0

    try:
        agent = build_live_agent(
            log_file=args.log_file,
            overwrite_log=args.overwrite_log,
        )
    except ProviderConfigurationError as exc:
        print(f"Configuration error ({exc.code}): {exc.message}")
        return 1
    except ProviderError as exc:
        print(f"Provider initialisation error ({exc.code}): {exc.message}")
        return 1

    return run_interactive_cli(agent)


if __name__ == "__main__":
    raise SystemExit(main())
