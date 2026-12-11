"""Structured JSON Lines (JSONL) logging for tool executions."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SENSITIVE_KEY_TOKENS = ("api_key", "apikey", "secret", "password", "token", "authorization")


def _redact_secrets(value: Any) -> Any:
    """Recursively mask any credential-like keys before writing logs."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_normalized = str(key).lower().replace("-", "_")
            if any(tok in key_normalized for tok in _SENSITIVE_KEY_TOKENS):
                sanitized[key] = "[REDACTED]"
            else:
                sanitized[key] = _redact_secrets(item)
        return sanitized
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    return value


class ToolExecutionLogger:
    """Writes one JSON Line record per tool execution attempt."""

    def __init__(
        self,
        session_id: str,
        log_dir: str | Path | None = None,
        log_file: str | Path | None = None,
        overwrite: bool = False,
    ) -> None:
        self.session_id = session_id
        self.records: list[dict[str, Any]] = []
        self.overwrite = overwrite
        self._initialized_file = False
        if log_file is not None:
            self.log_path: Path | None = Path(log_file)
        elif log_dir is not None:
            self.log_path = Path(log_dir) / f"{session_id}.jsonl"
        else:
            self.log_path = None

    def log_attempt(
        self,
        *,
        tool_name: str,
        model_arguments: Any,
        tool_arguments: dict[str, Any] | None,
        assistant_constraints: dict[str, Any] | None,
        attempt: int,
        status: str,
        duration_ms: float,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        execution_mode: str = "tool_invocation",
        reused_search_id: str | None = None,
    ) -> dict[str, Any]:
        """Record a single tool execution attempt or cache reuse in memory and optionally to JSONL."""
        record: dict[str, Any] = {
            "session_id": self.session_id,
            "tool_name": tool_name,
            "execution_mode": execution_mode,
            "model_arguments": _redact_secrets(deepcopy(model_arguments)),
            "tool_arguments": _redact_secrets(deepcopy(tool_arguments)),
            "assistant_constraints": _redact_secrets(deepcopy(assistant_constraints or {})),
            "attempt": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "duration_ms": round(duration_ms, 3),
        }
        if reused_search_id is not None:
            record["reused_search_id"] = reused_search_id
        if status == "success":
            record["result"] = deepcopy(result)
        else:
            record["error"] = {
                "code": error_code,
                "message": error_message,
            }

        self.records.append(record)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            file_mode = "w" if self.overwrite and not self._initialized_file else "a"
            with self.log_path.open(file_mode, encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._initialized_file = True
        return record
