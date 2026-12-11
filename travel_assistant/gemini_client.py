"""Google Gemini Developer API adapter using the Interactions API (gemini-4-hydrogen)."""

from __future__ import annotations

import os
import time
from copy import deepcopy
from dataclasses import dataclass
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

GEMINI_MODEL_ID = "gemini-4-hydrogen"
DEFAULT_THINKING_LEVEL = "medium"
DEFAULT_TIMEOUT_SECONDS = 60.0
API_KEY_ENV_VAR = "GEMINI_API_KEY"
MODEL_ENV_VAR = "GEMINI_MODEL"
MAX_TRANSIENT_ATTEMPTS = 2


class GeminiProviderError(ProviderError):
    """Base safe exception for Gemini provider failures (never exposes API keys)."""


class GeminiConfigurationError(GeminiProviderError, ProviderConfigurationError):
    """Raised when GEMINI_API_KEY or SDK configuration is missing or invalid."""


class GeminiAuthenticationError(GeminiProviderError):
    """Raised on authentication failures (HTTP 401)."""


class GeminiPermissionError(GeminiProviderError):
    """Raised on permission or model-access failures (HTTP 403)."""


class GeminiInvalidRequestError(GeminiProviderError):
    """Raised on malformed requests or unsupported parameters (HTTP 400/404/422)."""


class GeminiRateLimitError(GeminiProviderError):
    """Raised on rate-limit or quota exhaustion (HTTP 429)."""


class GeminiTimeoutError(GeminiProviderError):
    """Raised on request timeouts (not blindly retried to avoid duplicate interactions)."""


class GeminiServiceError(GeminiProviderError):
    """Raised on transient upstream service errors (HTTP 5xx or connection errors)."""


class GeminiResponseError(GeminiProviderError):
    """Raised when the Interactions API response shape or status is invalid."""


@dataclass
class _GeminiSessionCursor:
    """Per-session stateful interaction pointer and message-delta index."""

    previous_interaction_id: str | None = None
    synced_message_count: int = 0


def _sanitize_parameters_schema(parameters: dict[str, Any]) -> dict[str, Any]:
    """Convert internal JSON Schema to Gemini Interactions API compatible parameters."""
    cleaned = deepcopy(parameters)
    cleaned.pop("additionalProperties", None)
    props = cleaned.get("properties")
    if isinstance(props, dict):
        for prop_schema in props.values():
            if isinstance(prop_schema, dict):
                prop_schema.pop("additionalProperties", None)
                if "exclusiveMinimum" in prop_schema:
                    excl = prop_schema.pop("exclusiveMinimum")
                    if "minimum" not in prop_schema and isinstance(excl, (int, float)):
                        prop_schema["minimum"] = 1 if excl == 0 else excl
    return cleaned


def to_gemini_tool_declarations(tool_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map the three internal tool schemas to Gemini Interactions API FunctionParam dicts."""
    declarations: list[dict[str, Any]] = []
    for schema in tool_schemas:
        name = schema.get("name")
        if name not in ALLOWED_TOOL_NAMES:
            raise GeminiInvalidRequestError(
                "INVALID_TOOL_SCHEMA",
                f"Unsupported tool schema requested for Gemini: {name!r}.",
            )
        declarations.append(
            {
                "type": "function",
                "name": name,
                "description": schema.get("description", ""),
                "parameters": _sanitize_parameters_schema(schema.get("parameters", {})),
            }
        )
    return declarations


def _load_genai_modules() -> tuple[Any, Any, Any]:
    try:
        from google import genai
        from google.genai import errors, types
    except ImportError as exc:
        raise GeminiConfigurationError(
            "MISSING_SDK",
            "The 'google-genai' package is required for live Gemini mode. "
            "Install it with: pip install -r requirements.txt",
        ) from exc
    return genai, errors, types


# ---------------------------------------------------------------------------
# SDK Compatibility Section (google-genai==3.9.0 Interactions API errors)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _InteractionsErrorTypes:
    """Isolated compatibility container for Interactions API exception classes."""

    api_error: type[Exception] | None = None
    api_status_error: type[Exception] | None = None
    api_connection_error: type[Exception] | None = None
    api_timeout_error: type[Exception] | None = None
    api_response_validation_error: type[Exception] | None = None
    bad_request_error: type[Exception] | None = None
    authentication_error: type[Exception] | None = None
    permission_denied_error: type[Exception] | None = None
    not_found_error: type[Exception] | None = None
    conflict_error: type[Exception] | None = None
    unprocessable_entity_error: type[Exception] | None = None
    rate_limit_error: type[Exception] | None = None
    internal_server_error: type[Exception] | None = None


def _load_interactions_error_types() -> _InteractionsErrorTypes:
    """Resolve Interactions SDK exception classes from supported SDK modules."""
    module: Any = None
    for mod_name in ("google.genai._interactions_errors", "google.genai._gaos.lib.compat_errors"):
        try:
            module = __import__(mod_name, fromlist=["APIError"])
            break
        except ImportError:
            continue
    if module is None:
        return _InteractionsErrorTypes()
    return _InteractionsErrorTypes(
        api_error=getattr(module, "APIError", None),
        api_status_error=getattr(module, "APIStatusError", None),
        api_connection_error=getattr(module, "APIConnectionError", None),
        api_timeout_error=getattr(module, "APITimeoutError", None),
        api_response_validation_error=getattr(module, "APIResponseValidationError", None),
        bad_request_error=getattr(module, "BadRequestError", None),
        authentication_error=getattr(module, "AuthenticationError", None),
        permission_denied_error=getattr(module, "PermissionDeniedError", None),
        not_found_error=getattr(module, "NotFoundError", None),
        conflict_error=getattr(module, "ConflictError", None),
        unprocessable_entity_error=getattr(module, "UnprocessableEntityError", None),
        rate_limit_error=getattr(module, "RateLimitError", None),
        internal_server_error=getattr(module, "InternalServerError", None),
    )


def _is_instance_of(exc: Exception, cls: type[Exception] | None) -> bool:
    return cls is not None and isinstance(exc, cls)


def _extract_safe_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _validate_timeout_seconds(timeout_seconds: float | None) -> float | None:
    if timeout_seconds is None:
        return None
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("timeout_seconds must be a positive number.")
    value = float(timeout_seconds)
    if value <= 0 or value != value or value == float("inf"):
        raise ValueError("timeout_seconds must be a finite positive number.")
    return value


class GeminiInteractionsClient(LLMClient):
    """Stateful Gemini 4 Hydrogen adapter using the official google-genai Interactions API."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        sdk_client: Any,
        model: str = GEMINI_MODEL_ID,
        thinking_level: str = DEFAULT_THINKING_LEVEL,
        max_transient_attempts: int = MAX_TRANSIENT_ATTEMPTS,
        retry_delay_seconds: float = 0.5,
        request_timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if max_transient_attempts < 1:
            raise ValueError("max_transient_attempts must be at least 1.")
        validated_timeout = _validate_timeout_seconds(request_timeout_seconds)
        self._sdk_client = sdk_client
        self.model = model
        self.thinking_level = thinking_level
        self.max_transient_attempts = max_transient_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self.request_timeout_seconds = validated_timeout
        self._sessions: dict[str, _GeminiSessionCursor] = {}

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        thinking_level: str = DEFAULT_THINKING_LEVEL,
        max_transient_attempts: int = MAX_TRANSIENT_ATTEMPTS,
        retry_delay_seconds: float = 0.5,
        timeout_seconds: float | None = DEFAULT_TIMEOUT_SECONDS,
    ) -> "GeminiInteractionsClient":
        """Create a GeminiInteractionsClient authenticated via GEMINI_API_KEY."""
        validated_timeout = _validate_timeout_seconds(timeout_seconds)
        api_key = os.environ.get(API_KEY_ENV_VAR)
        if not isinstance(api_key, str) or not api_key.strip():
            raise GeminiConfigurationError(
                "MISSING_API_KEY",
                f"{API_KEY_ENV_VAR} environment variable is not set. "
                f"Configure {API_KEY_ENV_VAR} in a project-local .env file or shell environment "
                "before running live mode (for example: $env:GEMINI_API_KEY='your-key' in PowerShell "
                "or export GEMINI_API_KEY='your-key' in bash).",
            )
        if model is not None:
            resolved_model = model.strip() or GEMINI_MODEL_ID
        else:
            env_model = os.environ.get(MODEL_ENV_VAR)
            resolved_model = (
                env_model.strip()
                if isinstance(env_model, str) and env_model.strip()
                else GEMINI_MODEL_ID
            )
        genai, _errors, genai_types = _load_genai_modules()
        client_kwargs: dict[str, Any] = {"api_key": api_key.strip()}
        if validated_timeout is not None:
            timeout_ms = max(1, int(round(validated_timeout * 1000)))
            client_kwargs["http_options"] = genai_types.HttpOptions(timeout=timeout_ms)
        sdk_client = genai.Client(**client_kwargs)
        return cls(
            sdk_client=sdk_client,
            model=resolved_model,
            thinking_level=thinking_level,
            max_transient_attempts=max_transient_attempts,
            retry_delay_seconds=retry_delay_seconds,
            request_timeout_seconds=validated_timeout,
        )

    def get_interaction_id(self, session_id: str) -> str | None:
        """Return the active provider interaction ID for a session, if any."""
        cursor = self._sessions.get(session_id)
        return None if cursor is None else cursor.previous_interaction_id

    def reset_session(self, session_id: str) -> None:
        """Clear provider-side state tracking for a specific session."""
        self._sessions.pop(session_id, None)

    def _get_cursor(self, session_id: str | None) -> _GeminiSessionCursor:
        key = session_id or "__default__"
        if key not in self._sessions:
            self._sessions[key] = _GeminiSessionCursor()
        return self._sessions[key]

    @staticmethod
    def _build_delta_input(
        messages: list[ChatMessage],
        cursor: _GeminiSessionCursor,
    ) -> str | list[dict[str, Any]]:
        """Extract only unsent user or tool-result deltas for stateful continuation."""
        if len(messages) < cursor.synced_message_count:
            raise GeminiInvalidRequestError(
                "INVALID_SESSION_HISTORY",
                "Conversation history shrank unexpectedly for an active Gemini session.",
            )

        delta = messages[cursor.synced_message_count :]
        function_results: list[dict[str, Any]] = []
        user_messages: list[ChatMessage] = []

        for msg in delta:
            if msg.role == "assistant" or msg.role == "system":
                # Model outputs, function_calls, and thought signatures live server-side.
                continue
            if msg.role == "tool":
                if msg.tool_result is None:
                    raise GeminiInvalidRequestError(
                        "MISSING_TOOL_RESULT",
                        "Tool message in conversation delta is missing tool_result.",
                    )
                tr = msg.tool_result
                provider_call_id = tr.original_call_id or tr.call_id
                function_results.append(
                    {
                        "type": "function_result",
                        "call_id": provider_call_id,
                        "name": tr.tool_name,
                        "result": tr.to_payload(),
                        "is_error": not tr.ok,
                    }
                )
            elif msg.role == "user":
                user_messages.append(msg)

        if function_results and not user_messages:
            return function_results
        if len(user_messages) == 1 and not function_results:
            return user_messages[0].content
        if function_results or user_messages:
            steps: list[dict[str, Any]] = list(function_results)
            for user_msg in user_messages:
                steps.append(
                    {
                        "type": "user_input",
                        "content": [{"type": "text", "text": user_msg.content}],
                    }
                )
            return steps

        raise GeminiInvalidRequestError(
            "EMPTY_DELTA",
            "No new user input or tool results found to send to Gemini.",
        )

    def _map_http_status_error(
        self,
        *,
        status_code: int | None,
        api_status: str = "",
    ) -> GeminiProviderError:
        """Map HTTP status codes and RPC statuses into safe typed GeminiProviderError instances."""
        normalized_status = api_status.upper()
        if status_code == 401 or normalized_status == "UNAUTHENTICATED":
            return GeminiAuthenticationError(
                "AUTH_FAILED",
                "Gemini API authentication failed. Verify GEMINI_API_KEY.",
                retryable=False,
                status_code=status_code or 401,
            )
        if status_code == 403 or normalized_status == "PERMISSION_DENIED":
            return GeminiPermissionError(
                "PERMISSION_DENIED",
                f"Access denied for model '{self.model}'. Check API key permissions.",
                retryable=False,
                status_code=status_code or 403,
            )
        if status_code in (400, 404, 409, 422) or normalized_status in (
            "INVALID_ARGUMENT",
            "NOT_FOUND",
        ):
            return GeminiInvalidRequestError(
                "INVALID_PROVIDER_REQUEST",
                (
                    f"Gemini API rejected the request (HTTP {status_code})."
                    if status_code is not None
                    else "Gemini API rejected the request parameters."
                ),
                retryable=False,
                status_code=status_code,
            )
        if status_code == 429 or normalized_status == "RESOURCE_EXHAUSTED":
            return GeminiRateLimitError(
                "RATE_LIMITED",
                "Gemini API rate limit or quota exceeded. Please try again shortly.",
                retryable=True,
                status_code=status_code or 429,
            )
        if status_code == 504 or normalized_status == "DEADLINE_EXCEEDED":
            return GeminiTimeoutError(
                "PROVIDER_TIMEOUT",
                "Gemini API timed out while processing the request.",
                retryable=False,
                status_code=status_code or 504,
            )
        if isinstance(status_code, int) and 500 <= status_code < 600:
            return GeminiServiceError(
                "PROVIDER_UNAVAILABLE",
                f"Gemini API service error (HTTP {status_code}).",
                retryable=True,
                status_code=status_code,
            )
        if isinstance(status_code, int) and 400 <= status_code < 500:
            return GeminiInvalidRequestError(
                "INVALID_PROVIDER_REQUEST",
                f"Gemini API rejected the request (HTTP {status_code}).",
                retryable=False,
                status_code=status_code,
            )
        return GeminiServiceError(
            "PROVIDER_API_ERROR",
            f"Gemini API error ({status_code or 'unknown'}).",
            retryable=False,
            status_code=status_code,
        )

    def _map_sdk_exception(self, exc: Exception) -> GeminiProviderError:
        """Translate SDK/transport errors into safe typed GeminiProviderError subclasses."""
        if isinstance(exc, GeminiProviderError):
            return exc
        if isinstance(exc, TimeoutError):
            return GeminiTimeoutError(
                "PROVIDER_TIMEOUT",
                "The Gemini API request timed out. Please try again.",
                retryable=False,
            )
        if isinstance(exc, ConnectionError):
            return GeminiServiceError(
                "PROVIDER_CONNECTION_ERROR",
                "Unable to reach the Gemini API service. Please try again.",
                retryable=False,
            )

        ie = _load_interactions_error_types()
        if _is_instance_of(exc, ie.api_timeout_error):
            return GeminiTimeoutError(
                "PROVIDER_TIMEOUT",
                "The Gemini API request timed out. Please try again.",
                retryable=False,
            )
        if _is_instance_of(exc, ie.api_connection_error):
            return GeminiServiceError(
                "PROVIDER_CONNECTION_ERROR",
                "Unable to reach the Gemini API service. Please try again.",
                retryable=False,
            )
        if _is_instance_of(exc, ie.api_response_validation_error):
            return GeminiResponseError(
                "INVALID_RESPONSE_SCHEMA",
                "Gemini API returned a response that failed schema validation.",
                retryable=False,
                status_code=_extract_safe_status_code(exc),
            )
        if _is_instance_of(exc, ie.api_status_error) or _is_instance_of(exc, ie.api_error):
            status_code = _extract_safe_status_code(exc)
            if _is_instance_of(exc, ie.authentication_error):
                status_code = status_code or 401
            elif _is_instance_of(exc, ie.permission_denied_error):
                status_code = status_code or 403
            elif _is_instance_of(exc, ie.bad_request_error):
                status_code = status_code or 400
            elif _is_instance_of(exc, ie.not_found_error):
                status_code = status_code or 404
            elif _is_instance_of(exc, ie.conflict_error):
                status_code = status_code or 409
            elif _is_instance_of(exc, ie.unprocessable_entity_error):
                status_code = status_code or 422
            elif _is_instance_of(exc, ie.rate_limit_error):
                status_code = status_code or 429
            elif _is_instance_of(exc, ie.internal_server_error) and status_code is None:
                return GeminiServiceError(
                    "PROVIDER_UNAVAILABLE",
                    "Gemini API service is temporarily unavailable. Please try again.",
                    retryable=True,
                )
            return self._map_http_status_error(status_code=status_code)

        _, sdk_errors, _ = _load_genai_modules()
        if isinstance(exc, sdk_errors.ContinuationInterruptedError):
            return GeminiTimeoutError(
                "CONTINUATION_INTERRUPTED",
                "The Gemini API interaction was interrupted before completion. Please try again.",
                retryable=False,
            )
        if isinstance(exc, sdk_errors.APIError):
            return self._map_http_status_error(
                status_code=_extract_safe_status_code(exc),
                api_status=str(getattr(exc, "status", "") or ""),
            )

        return GeminiResponseError(
            "UNEXPECTED_PROVIDER_ERROR",
            f"Unexpected Gemini provider failure ({type(exc).__name__}).",
            retryable=False,
        )

    @staticmethod
    def _parse_interaction(interaction: Any) -> AssistantResponse:
        """Parse Gemini Interaction steps into normalized AssistantResponse."""
        if interaction is None:
            raise GeminiResponseError("EMPTY_RESPONSE", "Gemini returned an empty response.")

        interaction_id = getattr(interaction, "id", None)
        if not isinstance(interaction_id, str) or not interaction_id.strip():
            raise GeminiResponseError(
                "MISSING_INTERACTION_ID",
                "Gemini stateful interaction response did not include an interaction ID.",
            )

        status = str(getattr(interaction, "status", "") or "")
        if status in ("failed", "cancelled"):
            raise GeminiResponseError(
                "INTERACTION_FAILED",
                f"Gemini interaction ended with status '{status}'.",
            )

        steps = getattr(interaction, "steps", None)
        if steps is None:
            steps = []
        elif not isinstance(steps, list):
            raise GeminiResponseError(
                "MALFORMED_STEPS",
                "Gemini interaction response returned unexpected steps format.",
            )

        tool_calls: list[ToolCall] = []
        text_fragments: list[str] = []

        for step in steps:
            step_type = getattr(step, "type", None)
            if step_type == "thought":
                # Never surface private thought summaries or tamper with signatures.
                continue
            if step_type == "function_call":
                call_id = getattr(step, "id", None)
                name = getattr(step, "name", None)
                arguments = getattr(step, "arguments", None)
                if not isinstance(call_id, str) or not call_id.strip():
                    raise GeminiResponseError(
                        "MISSING_FUNCTION_CALL_ID",
                        "Gemini function_call step was missing an id.",
                    )
                if not isinstance(name, str) or not name.strip():
                    raise GeminiResponseError(
                        "MISSING_FUNCTION_NAME",
                        "Gemini function_call step was missing a tool name.",
                    )
                if arguments is None:
                    parsed_args: dict[str, Any] = {}
                elif isinstance(arguments, dict):
                    parsed_args = deepcopy(arguments)
                else:
                    raise GeminiResponseError(
                        "INVALID_FUNCTION_ARGUMENTS",
                        "Gemini function_call arguments were not an object.",
                    )
                tool_calls.append(
                    ToolCall(
                        call_id=call_id,
                        name=name,
                        arguments=parsed_args,
                        original_call_id=call_id,
                    )
                )
            elif step_type == "model_output":
                content_items = getattr(step, "content", None) or []
                for item in content_items:
                    if getattr(item, "type", None) == "text":
                        item_text = getattr(item, "text", None)
                        if isinstance(item_text, str) and item_text:
                            text_fragments.append(item_text)

        output_text = getattr(interaction, "output_text", None)
        if isinstance(output_text, str) and output_text:
            final_text = output_text
        else:
            final_text = "".join(text_fragments)

        return AssistantResponse(
            text=final_text,
            tool_calls=tool_calls,
            finish_reason=status or "completed",
        )

    def generate(
        self,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        system_prompt: str = "",
        session_id: str | None = None,
    ) -> AssistantResponse:
        """Send only new message deltas to Gemini Interactions API for this session."""
        cursor = self._get_cursor(session_id)
        input_payload = self._build_delta_input(messages, cursor)
        gemini_tools = to_gemini_tool_declarations(tool_schemas)

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "input": input_payload,
            "generation_config": {"thinking_level": self.thinking_level},
            "store": True,
        }
        if gemini_tools:
            request_kwargs["tools"] = gemini_tools
        if self.request_timeout_seconds is not None:
            request_kwargs["timeout"] = float(self.request_timeout_seconds)
        if system_prompt:
            request_kwargs["system_instruction"] = system_prompt
        if cursor.previous_interaction_id is not None:
            request_kwargs["previous_interaction_id"] = cursor.previous_interaction_id

        last_error: GeminiProviderError | None = None
        for attempt in range(1, self.max_transient_attempts + 1):
            try:
                interaction = self._sdk_client.interactions.create(**request_kwargs)
                parsed = self._parse_interaction(interaction)
                cursor.previous_interaction_id = interaction.id
                cursor.synced_message_count = len(messages)
                return parsed
            except Exception as exc:  # noqa: BLE001 — mapped to safe GeminiProviderError
                mapped = self._map_sdk_exception(exc)
                last_error = mapped
                if mapped.retryable and attempt < self.max_transient_attempts:
                    if self.retry_delay_seconds > 0:
                        time.sleep(self.retry_delay_seconds)
                    continue
                raise mapped from None

        assert last_error is not None
        raise last_error
