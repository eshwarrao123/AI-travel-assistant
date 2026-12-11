"""Bounded core agent loop coordinating SessionState, LLMClient, and ToolExecutor."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from travel_assistant.llm_client import ChatMessage, LLMClient, ToolCall, ToolResult
from travel_assistant.session import HotelVerificationRecord, SessionState
from travel_assistant.tool_executor import ToolExecutor
from travel_assistant.tool_schemas import get_tool_schemas
from travel_assistant.validation import prevalidate_stay_date_range

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "system_prompt.md"

_FALLBACK_SYSTEM_PROMPT = (
    "You are an AI travel assistant helping customers find hotels, price quotes, "
    "and cancellation policies using only the provided tools. Never invent prices, "
    "availability, or cancellation rules. Ask focused follow-up questions when "
    "destination, check-in/check-out dates, or adult guest count are missing."
)


def load_system_prompt(prompt_path: Path | None = None) -> str:
    """Load the runtime system prompt from prompts/system_prompt.md."""
    path = prompt_path or DEFAULT_PROMPT_PATH
    if path.is_file():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return _FALLBACK_SYSTEM_PROMPT


DEFAULT_SYSTEM_PROMPT = load_system_prompt()


@dataclass(frozen=True)
class AgentConfig:
    """Bounded execution limits for the tool-calling loop."""

    max_tool_rounds: int = 8
    max_tool_calls: int = 12
    system_prompt: str = field(default_factory=load_system_prompt)

    def __post_init__(self) -> None:
        if self.max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be at least 1.")
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1.")


@dataclass(frozen=True)
class AgentTurnResult:
    """Result of processing a single user message through the agent loop."""

    response_text: str
    tool_results: list[ToolResult]
    verified_recommendations: list[HotelVerificationRecord]
    rounds_used: int
    hit_execution_limit: bool
    validation_error: dict[str, str] | None = None


class TravelAgent:
    """Provider-independent agent engine with bounded tool execution."""

    def __init__(
        self,
        llm_client: LLMClient,
        session: SessionState,
        tool_executor: ToolExecutor,
        config: AgentConfig | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.session = session
        self.tool_executor = tool_executor
        self.config = config or AgentConfig()

    def _normalize_tool_calls(
        self, tool_calls: list[ToolCall]
    ) -> list[ToolCall]:
        """Assign session-unique internal call_ids while retaining original provider IDs."""
        normalized: list[ToolCall] = []
        for tc in tool_calls:
            internal_id, original_id = self.session.register_tool_call_id(tc.call_id)
            normalized.append(
                ToolCall(
                    call_id=internal_id,
                    name=tc.name,
                    arguments=tc.arguments,
                    original_call_id=original_id,
                )
            )
        return normalized

    def run_turn(self, user_message: str) -> AgentTurnResult:
        """Process one user message through bounded LLM <-> tool-executor rounds."""
        self.session.messages.append(ChatMessage(role="user", content=user_message))

        extracted_dates, date_error = prevalidate_stay_date_range(user_message)
        if date_error is not None:
            assert extracted_dates is not None
            if date_error.code == "OUTSIDE_FIXTURE":
                response_text = (
                    f"I cannot search for those stay dates ({extracted_dates.check_in_raw} to "
                    f"{extracted_dates.check_out_raw}): {date_error.message}"
                )
            else:
                response_text = (
                    f"I cannot search for those stay dates ({extracted_dates.check_in_raw} to "
                    f"{extracted_dates.check_out_raw}): {date_error.message} "
                    "Please provide a valid check-in and check-out date within 2027-01-10 "
                    "through 2027-01-31 (check-out by 2027-02-01)."
                )
            self.session.messages.append(ChatMessage(role="assistant", content=response_text))
            return AgentTurnResult(
                response_text=response_text,
                tool_results=[],
                verified_recommendations=self.session.get_verified_recommendations(),
                rounds_used=0,
                hit_execution_limit=False,
                validation_error={
                    "source": "python_deterministic_prevalidation",
                    "code": date_error.code,
                    "message": date_error.message,
                    "parsed_check_in": extracted_dates.check_in_raw,
                    "parsed_check_out": extracted_dates.check_out_raw,
                },
            )

        turn_tool_results: list[ToolResult] = []
        calls_executed = 0

        for round_index in range(1, self.config.max_tool_rounds + 1):
            assistant_response = self.llm_client.generate(
                messages=list(self.session.messages),
                tool_schemas=get_tool_schemas(),
                system_prompt=self.config.system_prompt,
                session_id=self.session.session_id,
            )

            if not assistant_response.has_tool_calls:
                self.session.messages.append(
                    ChatMessage(role="assistant", content=assistant_response.text)
                )
                return AgentTurnResult(
                    response_text=assistant_response.text,
                    tool_results=turn_tool_results,
                    verified_recommendations=self.session.get_verified_recommendations(),
                    rounds_used=round_index,
                    hit_execution_limit=False,
                )

            normalized_calls = self._normalize_tool_calls(list(assistant_response.tool_calls))
            self.session.messages.append(
                ChatMessage(
                    role="assistant",
                    content=assistant_response.text,
                    tool_calls=normalized_calls,
                )
            )

            hit_call_limit = False
            for tool_call in normalized_calls:
                if calls_executed >= self.config.max_tool_calls:
                    hit_call_limit = True
                    skipped_result = ToolResult(
                        call_id=tool_call.call_id,
                        tool_name=tool_call.name,
                        ok=False,
                        error_code="TOOL_CALL_LIMIT_REACHED",
                        error_message=(
                            "Tool call skipped because the maximum tool-call limit "
                            "for this turn was reached."
                        ),
                        attempts=0,
                        original_call_id=tool_call.original_call_id,
                    )
                    self.session.messages.append(
                        ChatMessage(
                            role="tool",
                            content=json.dumps(skipped_result.to_payload(), ensure_ascii=False),
                            tool_result=skipped_result,
                        )
                    )
                    continue

                result = replace(
                    self.tool_executor.execute(
                        tool_name=tool_call.name,
                        model_arguments=tool_call.arguments,
                        call_id=tool_call.call_id,
                    ),
                    original_call_id=tool_call.original_call_id,
                )
                calls_executed += 1
                turn_tool_results.append(result)
                self.session.messages.append(
                    ChatMessage(
                        role="tool",
                        content=json.dumps(result.to_payload(), ensure_ascii=False),
                        tool_result=result,
                    )
                )

            if hit_call_limit:
                limit_text = (
                    "I could not complete the request because the tool execution limit was reached."
                )
                self.session.messages.append(
                    ChatMessage(role="assistant", content=limit_text)
                )
                return AgentTurnResult(
                    response_text=limit_text,
                    tool_results=turn_tool_results,
                    verified_recommendations=self.session.get_verified_recommendations(),
                    rounds_used=round_index,
                    hit_execution_limit=True,
                )

        limit_text = (
            "I could not complete the request because the maximum number of tool rounds was reached."
        )
        self.session.messages.append(ChatMessage(role="assistant", content=limit_text))
        return AgentTurnResult(
            response_text=limit_text,
            tool_results=turn_tool_results,
            verified_recommendations=self.session.get_verified_recommendations(),
            rounds_used=self.config.max_tool_rounds,
            hit_execution_limit=True,
        )
