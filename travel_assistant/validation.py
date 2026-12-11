"""Deterministic input and tool-argument validation for the travel assistant."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from travel_assistant.tool_schemas import ALLOWED_TOOL_NAMES

FIXTURE_START = date(2027, 1, 10)
FIXTURE_END_CHECK_IN = date(2027, 1, 31)
FIXTURE_END_CHECK_OUT = date(2027, 2, 1)
MIN_ADULTS = 1
MAX_ADULTS = 4

_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_CONNECTOR_PATTERN = r"(?:\b(?:to|until|till|through)\b|[-–—])"
_ORDINAL_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DMY_PATTERN = rf"{_ORDINAL_DAY}\s+({_MONTH_PATTERN})\.?,?\s+(\d{{4}})"
_MDY_PATTERN = rf"({_MONTH_PATTERN})\.?\s+{_ORDINAL_DAY},?\s+(\d{{4}})"

_ISO_PAIR_RE = re.compile(
    rf"(?<!\d)(\d{{4}}-\d{{2}}-\d{{2}})\s*{_CONNECTOR_PATTERN}\s*(\d{{4}}-\d{{2}}-\d{{2}})(?!\d)",
    re.IGNORECASE,
)
_ISO_BETWEEN_RE = re.compile(
    r"\bbetween\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})(?!\d)",
    re.IGNORECASE,
)
_DMY_PAIR_RE = re.compile(
    rf"\b{_DMY_PATTERN}\s*{_CONNECTOR_PATTERN}\s*{_DMY_PATTERN}\b",
    re.IGNORECASE,
)
_DMY_BETWEEN_RE = re.compile(
    rf"\bbetween\s+{_DMY_PATTERN}\s+and\s+{_DMY_PATTERN}\b",
    re.IGNORECASE,
)
_MDY_PAIR_RE = re.compile(
    rf"\b{_MDY_PATTERN}\s*{_CONNECTOR_PATTERN}\s*{_MDY_PATTERN}\b",
    re.IGNORECASE,
)
_MDY_BETWEEN_RE = re.compile(
    rf"\bbetween\s+{_MDY_PATTERN}\s+and\s+{_MDY_PATTERN}\b",
    re.IGNORECASE,
)
_CROSS_MONTH_SAME_YEAR_RE = re.compile(
    rf"\b{_ORDINAL_DAY}\s+({_MONTH_PATTERN})\.?\s*{_CONNECTOR_PATTERN}\s*"
    rf"{_ORDINAL_DAY}\s+({_MONTH_PATTERN})\.?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_SHARED_MONTH_DMY_RE = re.compile(
    rf"\b{_ORDINAL_DAY}\s*{_CONNECTOR_PATTERN}\s*{_ORDINAL_DAY}\s+({_MONTH_PATTERN})\.?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_SHARED_MONTH_MDY_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+{_ORDINAL_DAY}\s*{_CONNECTOR_PATTERN}\s*{_ORDINAL_DAY},?\s+(\d{{4}})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedDateRange:
    """Result of narrow deterministic date-range extraction from user text."""

    check_in_raw: str
    check_out_raw: str
    unambiguous: bool


class ValidationError(Exception):
    """Structured deterministic validation error."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _format_candidate_iso(year_str: str, month_name: str, day_str: str) -> str:
    month_num = _MONTH_MAP[month_name.lower().rstrip(".")]
    return f"{int(year_str):04d}-{month_num:02d}-{int(day_str):02d}"


def extract_unambiguous_date_range(text: str) -> ExtractedDateRange | None:
    """Extract an explicit stay date range from customer text without guessing ambiguous phrasing."""
    if not isinstance(text, str) or not text.strip():
        return None

    candidates: list[tuple[int, int, str, str]] = []

    for pattern in (_ISO_PAIR_RE, _ISO_BETWEEN_RE):
        for match in pattern.finditer(text):
            candidates.append((match.start(), match.end(), match.group(1), match.group(2)))

    for pattern in (_DMY_PAIR_RE, _DMY_BETWEEN_RE):
        for match in pattern.finditer(text):
            d1, m1, y1, d2, m2, y2 = match.groups()
            candidates.append(
                (
                    match.start(),
                    match.end(),
                    _format_candidate_iso(y1, m1, d1),
                    _format_candidate_iso(y2, m2, d2),
                )
            )

    for pattern in (_MDY_PAIR_RE, _MDY_BETWEEN_RE):
        for match in pattern.finditer(text):
            m1, d1, y1, m2, d2, y2 = match.groups()
            candidates.append(
                (
                    match.start(),
                    match.end(),
                    _format_candidate_iso(y1, m1, d1),
                    _format_candidate_iso(y2, m2, d2),
                )
            )

    for match in _CROSS_MONTH_SAME_YEAR_RE.finditer(text):
        d1, m1, d2, m2, year = match.groups()
        candidates.append(
            (
                match.start(),
                match.end(),
                _format_candidate_iso(year, m1, d1),
                _format_candidate_iso(year, m2, d2),
            )
        )

    for match in _SHARED_MONTH_DMY_RE.finditer(text):
        d1, d2, month_name, year = match.groups()
        candidates.append(
            (
                match.start(),
                match.end(),
                _format_candidate_iso(year, month_name, d1),
                _format_candidate_iso(year, month_name, d2),
            )
        )

    for match in _SHARED_MONTH_MDY_RE.finditer(text):
        month_name, d1, d2, year = match.groups()
        candidates.append(
            (
                match.start(),
                match.end(),
                _format_candidate_iso(year, month_name, d1),
                _format_candidate_iso(year, month_name, d2),
            )
        )

    if not candidates:
        return None

    # Keep longest non-overlapping spans so sub-patterns never duplicate a full match.
    candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    accepted: list[tuple[int, int, str, str]] = []
    for cand in candidates:
        c_start, c_end, _, _ = cand
        if any(not (c_end <= a_start or c_start >= a_end) for a_start, a_end, _, _ in accepted):
            continue
        accepted.append(cand)

    accepted.sort(key=lambda item: item[0])
    _, _, first_in, first_out = accepted[0]
    return ExtractedDateRange(
        check_in_raw=first_in,
        check_out_raw=first_out,
        unambiguous=(len(accepted) == 1),
    )


def prevalidate_stay_date_range(
    text: str,
) -> tuple[ExtractedDateRange | None, ValidationError | None]:
    """Deterministically validate an unambiguous extracted stay date pair before LLM invocation."""
    extracted = extract_unambiguous_date_range(text)
    if extracted is None or not extracted.unambiguous:
        return extracted, None
    try:
        validate_stay_dates(extracted.check_in_raw, extracted.check_out_raw)
    except ValidationError as exc:
        return extracted, exc
    return extracted, None


def validate_destination(value: Any) -> str:
    """Validate destination as a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("INVALID_DESTINATION", "Provide a non-empty destination.")
    return value.strip()


def validate_iso_date(value: Any) -> date:
    """Validate strict YYYY-MM-DD calendar date string."""
    if not isinstance(value, str):
        raise ValidationError("INVALID_DATE", "Dates must use YYYY-MM-DD.")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValidationError(
            "INVALID_DATE", "Dates must use YYYY-MM-DD and be valid calendar dates."
        ) from None
    if parsed.isoformat() != value:
        raise ValidationError("INVALID_DATE", "Dates must use YYYY-MM-DD.")
    return parsed


def validate_stay_dates(check_in: Any, check_out: Any) -> tuple[date, date]:
    """Validate check-in and check-out dates, ordering, and fixture window."""
    start = validate_iso_date(check_in)
    end = validate_iso_date(check_out)
    if end <= start:
        raise ValidationError("INVALID_STAY", "Check-out date must be after check-in date.")
    if start < FIXTURE_START or end > FIXTURE_END_CHECK_OUT:
        raise ValidationError(
            "OUTSIDE_FIXTURE",
            "Use stays from 2027-01-10 through 2027-01-31, with check-out by 2027-02-01.",
        )
    return start, end


def validate_check_in_date(check_in: Any) -> date:
    """Validate check-in date for cancellation policy lookup."""
    start = validate_iso_date(check_in)
    if not FIXTURE_START <= start <= FIXTURE_END_CHECK_IN:
        raise ValidationError(
            "OUTSIDE_FIXTURE",
            "Use a check-in date from 2027-01-10 through 2027-01-31.",
        )
    return start


def validate_adults(value: Any) -> int:
    """Validate adult count as an actual integer from 1 to 4 (rejecting booleans)."""
    if type(value) is not int or not MIN_ADULTS <= value <= MAX_ADULTS:
        raise ValidationError("INVALID_GUESTS", "Adults must be an integer from 1 to 4.")
    return value


def validate_identifier(value: Any, label: str) -> str:
    """Validate hotel_id or rate_id as a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("INVALID_ARGUMENTS", f"{label} must be a non-empty string.")
    return value.strip()


def validate_budget(value: Any) -> int | float:
    """Validate optional nightly budget as a finite positive number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError("INVALID_BUDGET", "Nightly budget must be a positive number in INR.")
    if not math.isfinite(value) or value <= 0:
        raise ValidationError("INVALID_BUDGET", "Nightly budget must be greater than zero.")
    return value


def _check_allowed_keys(
    arguments: dict[str, Any],
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    allowed = required | (optional or set())
    missing = sorted(required - arguments.keys())
    if missing:
        raise ValidationError(
            "INVALID_ARGUMENTS",
            f"Missing required argument(s): {', '.join(missing)}.",
        )
    unexpected = sorted(arguments.keys() - allowed)
    if unexpected:
        raise ValidationError(
            "INVALID_ARGUMENTS",
            f"Unexpected argument(s): {', '.join(unexpected)}.",
        )


def validate_tool_arguments(
    tool_name: str, model_arguments: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate model-facing arguments and separate Python tool args from assistant constraints."""
    if tool_name not in ALLOWED_TOOL_NAMES:
        raise ValidationError("UNKNOWN_TOOL", f"Unsupported tool: {tool_name!r}.")
    if not isinstance(model_arguments, dict):
        raise ValidationError("INVALID_ARGUMENTS", "Tool arguments must be a JSON object.")

    if tool_name == "search_availability":
        _check_allowed_keys(
            model_arguments,
            required={"destination", "check_in", "check_out", "adults"},
            optional={"max_nightly_budget_inr"},
        )
        destination = validate_destination(model_arguments["destination"])
        validate_stay_dates(model_arguments["check_in"], model_arguments["check_out"])
        adults = validate_adults(model_arguments["adults"])

        tool_args = {
            "destination": destination,
            "check_in": model_arguments["check_in"],
            "check_out": model_arguments["check_out"],
            "adults": adults,
        }
        assistant_constraints: dict[str, Any] = {}
        if (
            "max_nightly_budget_inr" in model_arguments
            and model_arguments["max_nightly_budget_inr"] is not None
        ):
            assistant_constraints["max_nightly_budget_inr"] = validate_budget(
                model_arguments["max_nightly_budget_inr"]
            )
        return tool_args, assistant_constraints

    if tool_name == "calculate_quote":
        _check_allowed_keys(
            model_arguments,
            required={"hotel_id", "rate_id", "check_in", "check_out", "adults"},
        )
        hotel_id = validate_identifier(model_arguments["hotel_id"], "hotel_id")
        rate_id = validate_identifier(model_arguments["rate_id"], "rate_id")
        validate_stay_dates(model_arguments["check_in"], model_arguments["check_out"])
        adults = validate_adults(model_arguments["adults"])
        return (
            {
                "hotel_id": hotel_id,
                "rate_id": rate_id,
                "check_in": model_arguments["check_in"],
                "check_out": model_arguments["check_out"],
                "adults": adults,
            },
            {},
        )

    # get_cancellation_policy
    _check_allowed_keys(
        model_arguments,
        required={"hotel_id", "rate_id", "check_in"},
    )
    hotel_id = validate_identifier(model_arguments["hotel_id"], "hotel_id")
    rate_id = validate_identifier(model_arguments["rate_id"], "rate_id")
    validate_check_in_date(model_arguments["check_in"])
    return (
        {
            "hotel_id": hotel_id,
            "rate_id": rate_id,
            "check_in": model_arguments["check_in"],
        },
        {},
    )
