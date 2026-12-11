"""Groq Chat Completions adapter for the AI Travel Assistant (openai/gpt-oss-120b)."""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from typing import Any

from travel_assistant.llm_client import (
    AssistantResponse,
    ChatMessage,
    LLMClient,
    ProviderConfigurationError,
    ProviderError,
    ToolCall,
)
from travel_assistant.tool_schemas import ALLOWED_TOOL_NAMES

GROQ_MODEL_ID = "openai/gpt-oss-120b"
GROQ_API_KEY_ENV_VAR = "GROQ_API_KEY"
GROQ_MODEL_ENV_VAR = "GROQ_MODEL"
DEFAULT_GROQ_TIMEOUT_SECONDS = 60.0
DEFAULT_GROQ_TEMPERATURE = 0.0
MAX_TRANSIENT_ATTEMPTS = 2
MAX_RETRY_DELAY_SECONDS = 60.0


class GroqProviderError(ProviderError):
    """Base safe exception for Groq provider failures (never exposes API keys)."""


class GroqConfigurationError(GroqProviderError, ProviderConfigurationError):
    """Raised when GROQ_API_KEY or Groq SDK configuration is missing or invalid."""


class GroqAuthenticationError(GroqProviderError):
    """Raised on authentication failures (HTTP 401)."""


class GroqPermissionError(GroqProviderError):
    """Raised on permission failures (HTTP 403)."""


class GroqInvalidRequestError(GroqProviderError):
    """Raised on malformed requests, invalid parameters, or unknown models (HTTP 400/404/422)."""


class GroqRateLimitError(GroqProviderError):
    """Raised on rate-limit or quota exhaustion (HTTP 429)."""


class GroqTimeoutError(GroqProviderError):
    """Raised on request timeouts (never retried blindly to avoid duplicate actions)."""


class GroqServiceError(GroqProviderError):
    """Raised on upstream service or connection failures."""


class GroqResponseError(GroqProviderError):
    """Raised when the Groq response shape or tool-call payload is invalid."""


def _load_groq_module() -> Any:
    try:
        import groq
    except ImportError as exc:
        raise GroqConfigurationError(
            "MISSING_SDK",
            "The 'groq' package is required for live Groq mode. "
            "Install it with: pip install -r requirements.txt",
        ) from exc
    return groq


def _validate_timeout_seconds(timeout_seconds: float | None) -> float | None:
    if timeout_seconds is None:
        return None
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("timeout_seconds must be a positive number.")
    value = float(timeout_seconds)
    if value <= 0 or value != value or value == float("inf"):
        raise ValueError("timeout_seconds must be a finite positive number.")
    return value


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return status
    return None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    if value <= 0 or value != value or value == float("inf"):
        return None
    return min(value + 0.5, MAX_RETRY_DELAY_SECONDS)


def to_groq_tool_declarations(tool_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal tool schemas to Groq/OpenAI Chat Completions function definitions."""
    declarations: list[dict[str, Any]] = []
    for schema in tool_schemas:
        name = schema.get("name")
        if name not in ALLOWED_TOOL_NAMES:
            raise GroqInvalidRequestError(
                "INVALID_TOOL_SCHEMA",
                f"Unsupported tool schema requested for Groq: {name!r}.",
            )
        declarations.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": schema.get("description", ""),
                    "parameters": deepcopy(schema.get("parameters", {})),
                },
            }
        )
    return declarations


class GroqChatClient(LLMClient):
    """Stateless-request Chat Completions adapter using the official Groq Python SDK."""

    provider_name = "groq"

    def __init__(
        self,
        *,
        sdk_client: Any,
        model: str = GROQ_MODEL_ID,
        temperature: float = DEFAULT_GROQ_TEMPERATURE,
        max_transient_attempts: int = MAX_TRANSIENT_ATTEMPTS,
        retry_delay_seconds: float = 0.5,
        request_timeout_seconds: float | None = DEFAULT_GROQ_TIMEOUT_SECONDS,
    ) -> None:
        if max_transient_attempts < 1:
            raise ValueError("max_transient_attempts must be at least 1.")
        validated_timeout = _validate_timeout_seconds(request_timeout_seconds)
        self._sdk_client = sdk_client
        self.model = model
        self.temperature = temperature
        self.max_transient_attempts = max_transient_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self.request_timeout_seconds = validated_timeout

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        temperature: float = DEFAULT_GROQ_TEMPERATURE,
        max_transient_attempts: int = MAX_TRANSIENT_ATTEMPTS,
        retry_delay_seconds: float = 0.5,
        timeout_seconds: float | None = DEFAULT_GROQ_TIMEOUT_SECONDS,
    ) -> "GroqChatClient":
        """Create a GroqChatClient authenticated via GROQ_API_KEY."""
        validated_timeout = _validate_timeout_seconds(timeout_seconds)
        api_key = os.environ.get(GROQ_API_KEY_ENV_VAR)
        if not isinstance(api_key, str) or not api_key.strip():
            raise GroqConfigurationError(
                "MISSING_API_KEY",
                f"{GROQ_API_KEY_ENV_VAR} environment variable is not set. "
                f"Configure {GROQ_API_KEY_ENV_VAR} in a project-local .env file or shell environment "
                "before running live Groq mode (for example: $env:GROQ_API_KEY='your-key' in PowerShell "
                "or export GROQ_API_KEY='your-key' in bash).",
            )
        if model is not None:
            resolved_model = model.strip() or GROQ_MODEL_ID
        else:
            env_model = os.environ.get(GROQ_MODEL_ENV_VAR)
            resolved_model = (
                env_model.strip()
                if isinstance(env_model, str) and env_model.strip()
                else GROQ_MODEL_ID
            )

        groq_mod = _load_groq_module()
        client_kwargs: dict[str, Any] = {
            "api_key": api_key.strip(),
            # Disable internal SDK retries so GroqChatClient controls bounded retry policy explicitly.
            "max_retries": 0,
        }
        if validated_timeout is not None:
            client_kwargs["timeout"] = validated_timeout
        sdk_client = groq_mod.Groq(**client_kwargs)
        return cls(
            sdk_client=sdk_client,
            model=resolved_model,
            temperature=temperature,
            max_transient_attempts=max_transient_attempts,
            retry_delay_seconds=retry_delay_seconds,
            request_timeout_seconds=validated_timeout,
        )

    @staticmethod
    def _build_messages(
        messages: list[ChatMessage],
        system_prompt: str,
    ) -> list[dict[str, Any]]:
        """Convert normalized conversation history into Groq Chat Completions messages."""
        api_messages: list[dict[str, Any]] = []
        if system_prompt:
            api_messages.append({"role": "system", "content": system_prompt})

        for msg in messages:
            if msg.role == "system":
                api_messages.append({"role": "system", "content": msg.content})
            elif msg.role == "user":
                api_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                if msg.tool_calls:
                    api_messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content if msg.content else None,
                            "tool_calls": [
                                {
                                    "id": tc.original_call_id or tc.call_id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                    },
                                }
                                for tc in msg.tool_calls
                            ],
                        }
                    )
                else:
                    api_messages.append({"role": "assistant", "content": msg.content})
            elif msg.role == "tool":
                if msg.tool_result is None:
                    raise GroqInvalidRequestError(
                        "MISSING_TOOL_RESULT",
                        "Tool message in conversation history is missing tool_result.",
                    )
                tr = msg.tool_result
                provider_call_id = tr.original_call_id or tr.call_id
                api_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": provider_call_id,
                        "name": tr.tool_name,
                        "content": json.dumps(tr.to_payload(), ensure_ascii=False),
                    }
                )
            else:
                raise GroqInvalidRequestError(
                    "INVALID_MESSAGE_ROLE",
                    f"Unsupported conversation message role: {msg.role!r}.",
                )

        return api_messages

    @staticmethod
    def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
        """Parse Groq function-call JSON arguments safely."""
        if raw_arguments is None:
            return {}
        if isinstance(raw_arguments, dict):
            return deepcopy(raw_arguments)
        if isinstance(raw_arguments, str):
            stripped = raw_arguments.strip()
            if not stripped:
                return {}
            try:
                parsed = json.loads(stripped)
            except ValueError as exc:
                raise GroqResponseError(
                    "INVALID_TOOL_ARGUMENTS",
                    "Groq tool call arguments were not valid JSON.",
                ) from exc
            if not isinstance(parsed, dict):
                raise GroqResponseError(
                    "INVALID_TOOL_ARGUMENTS",
                    "Groq tool call arguments must decode to a JSON object.",
                )
            return parsed
        raise GroqResponseError(
            "INVALID_TOOL_ARGUMENTS",
            "Groq tool call arguments had an unsupported type.",
        )

    @classmethod
    def _parse_completion(cls, completion: Any) -> AssistantResponse:
        """Parse a Groq ChatCompletion response into normalized AssistantResponse."""
        if completion is None:
            raise GroqResponseError("EMPTY_RESPONSE", "Groq returned an empty response.")
        choices = getattr(completion, "choices", None)
        if not isinstance(choices, list) or not choices:
            raise GroqResponseError("MISSING_CHOICES", "Groq response contained no choices.")

        first_choice = choices[0]
        message = getattr(first_choice, "message", None)
        if message is None:
            raise GroqResponseError("MISSING_MESSAGE", "Groq choice contained no message.")

        raw_content = getattr(message, "content", None)
        text = raw_content if isinstance(raw_content, str) else ""

        tool_calls: list[ToolCall] = []
        raw_tool_calls = getattr(message, "tool_calls", None) or []
        for raw_tc in raw_tool_calls:
            call_id = getattr(raw_tc, "id", None)
            if not isinstance(call_id, str) or not call_id.strip():
                raise GroqResponseError(
                    "MISSING_TOOL_CALL_ID",
                    "Groq tool call was missing an id.",
                )
            fn = getattr(raw_tc, "function", None)
            name = getattr(fn, "name", None) if fn is not None else None
            if not isinstance(name, str) or not name.strip():
                raise GroqResponseError(
                    "MISSING_TOOL_NAME",
                    "Groq tool call was missing a function name.",
                )
            parsed_args = cls._parse_tool_arguments(getattr(fn, "arguments", None))
            tool_calls.append(
                ToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=parsed_args,
                    original_call_id=call_id,
                )
            )

        finish_reason = str(getattr(first_choice, "finish_reason", None) or "stop")
        return AssistantResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
        )

    def _map_http_status_error(self, status_code: int | None) -> GroqProviderError:
        if status_code == 401:
            return GroqAuthenticationError(
                "AUTH_FAILED",
                "Groq API authentication failed. Verify GROQ_API_KEY.",
                retryable=False,
                status_code=401,
            )
        if status_code == 403:
            return GroqPermissionError(
                "PERMISSION_DENIED",
                f"Access denied for Groq model '{self.model}'. Check API key permissions.",
                retryable=False,
                status_code=403,
            )
        if status_code == 404:
            return GroqInvalidRequestError(
                "MODEL_NOT_FOUND",
                f"Groq model '{self.model}' or endpoint was not found (HTTP 404).",
                retryable=False,
                status_code=404,
            )
        if status_code in (400, 409, 422):
            return GroqInvalidRequestError(
                "INVALID_PROVIDER_REQUEST",
                f"Groq API rejected the request (HTTP {status_code}).",
                retryable=False,
                status_code=status_code,
            )
        if status_code == 429:
            return GroqRateLimitError(
                "RATE_LIMITED",
                "Groq API rate limit or quota exceeded. Please try again shortly.",
                retryable=True,
                status_code=429,
            )
        if status_code == 504:
            return GroqTimeoutError(
                "PROVIDER_TIMEOUT",
                "Groq API timed out while processing the request.",
                retryable=False,
                status_code=504,
            )
        if isinstance(status_code, int) and 500 <= status_code < 600:
            return GroqServiceError(
                "PROVIDER_UNAVAILABLE",
                f"Groq API service error (HTTP {status_code}).",
                retryable=True,
                status_code=status_code,
            )
        if isinstance(status_code, int) and 400 <= status_code < 500:
            return GroqInvalidRequestError(
                "INVALID_PROVIDER_REQUEST",
                f"Groq API rejected the request (HTTP {status_code}).",
                retryable=False,
                status_code=status_code,
            )
        return GroqServiceError(
            "PROVIDER_API_ERROR",
            f"Groq API error ({status_code or 'unknown'}).",
            retryable=False,
            status_code=status_code,
        )

    def _map_sdk_exception(self, exc: Exception) -> GroqProviderError:
        """Translate Groq SDK and transport errors into safe typed GroqProviderError subclasses."""
        if isinstance(exc, GroqProviderError):
            return exc
        if isinstance(exc, TimeoutError):
            return GroqTimeoutError(
                "PROVIDER_TIMEOUT",
                "The Groq API request timed out. Please try again.",
                retryable=False,
            )
        if isinstance(exc, ConnectionError):
            return GroqServiceError(
                "PROVIDER_CONNECTION_ERROR",
                "Unable to reach the Groq API service. Please try again.",
                retryable=False,
            )

        groq_mod = _load_groq_module()
        if isinstance(exc, groq_mod.APITimeoutError):
            return GroqTimeoutError(
                "PROVIDER_TIMEOUT",
                "The Groq API request timed out. Please try again.",
                retryable=False,
            )
        if isinstance(exc, groq_mod.APIConnectionError):
            return GroqServiceError(
                "PROVIDER_CONNECTION_ERROR",
                "Unable to reach the Groq API service. Please try again.",
                retryable=False,
            )
        if isinstance(exc, groq_mod.APIResponseValidationError):
            return GroqResponseError(
                "INVALID_RESPONSE_SCHEMA",
                "Groq API returned a response that failed schema validation.",
                retryable=False,
                status_code=_extract_status_code(exc),
            )
        if isinstance(exc, groq_mod.AuthenticationError):
            return self._map_http_status_error(_extract_status_code(exc) or 401)
        if isinstance(exc, groq_mod.PermissionDeniedError):
            return self._map_http_status_error(_extract_status_code(exc) or 403)
        if isinstance(exc, groq_mod.NotFoundError):
            return self._map_http_status_error(_extract_status_code(exc) or 404)
        if isinstance(exc, (groq_mod.BadRequestError, groq_mod.ConflictError, groq_mod.UnprocessableEntityError)):
            return self._map_http_status_error(_extract_status_code(exc) or 400)
        if isinstance(exc, groq_mod.RateLimitError):
            return self._map_http_status_error(_extract_status_code(exc) or 429)
        if isinstance(exc, groq_mod.InternalServerError):
            status_code = _extract_status_code(exc)
            if status_code is None:
                return GroqServiceError(
                    "PROVIDER_UNAVAILABLE",
                    "Groq API service is temporarily unavailable. Please try again.",
                    retryable=True,
                )
            return self._map_http_status_error(status_code)
        if isinstance(exc, (groq_mod.APIStatusError, groq_mod.APIError)):
            return self._map_http_status_error(_extract_status_code(exc))

        return GroqResponseError(
            "UNEXPECTED_PROVIDER_ERROR",
            f"Unexpected Groq provider failure ({type(exc).__name__}).",
            retryable=False,
        )

    def generate(
        self,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        system_prompt: str = "",
        session_id: str | None = None,
    ) -> AssistantResponse:
        """Send full normalized conversation history to Groq Chat Completions API."""
        del session_id  # Session isolation lives in each caller's SessionState.messages.
        api_messages = self._build_messages(messages, system_prompt)
        groq_tools = to_groq_tool_declarations(tool_schemas)

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "temperature": self.temperature,
        }
        if groq_tools:
            request_kwargs["tools"] = groq_tools
            request_kwargs["tool_choice"] = "auto"
            # openai/gpt-oss-120b does not support parallel tool calls; enforce sequential flow.
            request_kwargs["parallel_tool_calls"] = False
        if self.request_timeout_seconds is not None:
            request_kwargs["timeout"] = float(self.request_timeout_seconds)

        last_error: GroqProviderError | None = None
        for attempt in range(1, self.max_transient_attempts + 1):
            try:
                completion = self._sdk_client.chat.completions.create(**request_kwargs)
                return self._parse_completion(completion)
            except Exception as exc:  # noqa: BLE001 — mapped to safe GroqProviderError
                mapped = self._map_sdk_exception(exc)
                last_error = mapped
                if mapped.retryable and attempt < self.max_transient_attempts:
                    if self.retry_delay_seconds > 0:
                        retry_after = (
                            _extract_retry_after_seconds(exc)
                            if isinstance(mapped, GroqRateLimitError)
                            else None
                        )
                        delay = (
                            max(self.retry_delay_seconds, retry_after)
                            if retry_after is not None
                            else self.retry_delay_seconds
                        )
                        time.sleep(min(delay, MAX_RETRY_DELAY_SECONDS))
                    continue
                raise mapped from None

        assert last_error is not None
        raise last_error
