"""Model-facing JSON schemas for the three supported travel assistant tools."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

ALLOWED_TOOL_NAMES: tuple[str, ...] = (
    "search_availability",
    "calculate_quote",
    "get_cancellation_policy",
)

_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_availability",
        "description": (
            "Search for available single-room hotel rates for a destination, stay dates, "
            "and adult guest count. Optionally accepts max_nightly_budget_inr as an "
            "assistant-side filter applied after search."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["destination", "check_in", "check_out", "adults"],
            "properties": {
                "destination": {
                    "type": "string",
                    "minLength": 1,
                    "description": "City or destination name (e.g., 'Goa').",
                },
                "check_in": {
                    "type": "string",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                    "description": "Check-in date in YYYY-MM-DD format (2027-01-10 to 2027-01-31).",
                },
                "check_out": {
                    "type": "string",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                    "description": "Check-out date in YYYY-MM-DD format, after check_in and by 2027-02-01.",
                },
                "adults": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "description": "Number of adult guests (integer from 1 to 4).",
                },
                "max_nightly_budget_inr": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": (
                        "Optional assistant-side nightly room budget in INR before taxes and fees. "
                        "Used for post-search filtering; not sent to the availability tool."
                    ),
                },
            },
        },
    },
    {
        "name": "calculate_quote",
        "description": (
            "Calculate the full price quote (room subtotal, tax, booking fee, and total in INR) "
            "for a hotel_id and rate_id returned by a prior availability search."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["hotel_id", "rate_id", "check_in", "check_out", "adults"],
            "properties": {
                "hotel_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Hotel identifier returned by search_availability.",
                },
                "rate_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Rate identifier returned by search_availability for that hotel.",
                },
                "check_in": {
                    "type": "string",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                    "description": "Check-in date in YYYY-MM-DD format matching the search.",
                },
                "check_out": {
                    "type": "string",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                    "description": "Check-out date in YYYY-MM-DD format matching the search.",
                },
                "adults": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "description": "Number of adult guests (integer 1 to 4) matching the search.",
                },
            },
        },
    },
    {
        "name": "get_cancellation_policy",
        "description": (
            "Retrieve the cancellation policy and free-cancellation deadline (in Asia/Kolkata) "
            "for a hotel_id and rate_id returned by a prior availability search."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["hotel_id", "rate_id", "check_in"],
            "properties": {
                "hotel_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Hotel identifier returned by search_availability.",
                },
                "rate_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Rate identifier returned by search_availability for that hotel.",
                },
                "check_in": {
                    "type": "string",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                    "description": "Check-in date in YYYY-MM-DD format (2027-01-10 to 2027-01-31).",
                },
            },
        },
    },
]


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return defensive copies of the model-facing tool schemas."""
    return deepcopy(_TOOL_SCHEMAS)


def get_tool_schema_map() -> dict[str, dict[str, Any]]:
    """Return tool schemas keyed by tool name."""
    return {schema["name"]: schema for schema in get_tool_schemas()}
