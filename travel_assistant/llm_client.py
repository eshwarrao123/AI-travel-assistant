"""Provider-independent LLM interface, normalized message types, and FakeLLMClient."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool invocation request emitted by an LLM."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    original_call_id: str | None = None


@dataclass(frozen=True)
class ToolResult:
    """Normalized deterministic result returned after executing a tool."""

    call_id: str
    tool_name: str
    ok: bool
    data: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    attempts: int = 1
    original_call_id: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable payload suitable for sending back to an LLM."""
        payload: dict[str, Any]
        if self.ok:
            payload = {
                "call_id": self.call_id,
                "tool_name": self.tool_name,
                "ok": True,
                "attempts": self.attempts,
                "data": self.data,
            }
        else:
            payload = {
                "call_id": self.call_id,
                "tool_name": self.tool_name,
                "ok": False,
                "attempts": self.attempts,
                "error": {
                    "code": self.error_code,
                    "message": self.error_message,
                },
            }
        if self.original_call_id is not None:
            payload["original_call_id"] = self.original_call_id
        return payload


@dataclass(frozen=True)
class ChatMessage:
    """Provider-independent conversation message."""

    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_result: ToolResult | None = None


@dataclass(frozen=True)
class AssistantResponse:
    """Normalized response returned by an LLMClient implementation."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class ProviderError(Exception):
    """Base safe exception for LLM provider failures (never exposes API keys or stack traces)."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        super().__init__(message)


class ProviderConfigurationError(ProviderError):
    """Raised when provider selection, API keys, or SDK configuration is missing or invalid."""


class LLMClient(ABC):
    """Abstract interface isolating the core agent from any specific LLM provider."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        system_prompt: str = "",
        session_id: str | None = None,
    ) -> AssistantResponse:
        """Generate an assistant response or tool-call requests for the conversation."""


ScriptStep = AssistantResponse | Callable[[list[ChatMessage], list[dict[str, Any]]], AssistantResponse]


class FakeLLMClient(LLMClient):
    """Deterministic scripted test double for Phase 1 testing (not a real AI model)."""

    def __init__(self, script: Sequence[ScriptStep]) -> None:
        self._script: list[ScriptStep] = list(script)
        self._cursor = 0
        self.recorded_requests: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        system_prompt: str = "",
        session_id: str | None = None,
    ) -> AssistantResponse:
        self.recorded_requests.append(
            {
                "messages": deepcopy(messages),
                "tool_schemas": deepcopy(tool_schemas),
                "system_prompt": system_prompt,
                "session_id": session_id,
            }
        )
        if self._cursor >= len(self._script):
            raise RuntimeError(
                f"FakeLLMClient script exhausted after {self._cursor} generate() call(s)."
            )
        step = self._script[self._cursor]
        self._cursor += 1
        if callable(step):
            return step(messages, tool_schemas)
        return step
