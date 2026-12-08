"""Deterministic, fictional hotel tools for the AI intern assignment.

Standard library only. Money values are whole INR for this fixture.
No network calls, real inventory, bookings, or payments are involved.
"""

import json
import os
from datetime import date, timedelta
from pathlib import Path


class ToolError(Exception):
    """Map code and message into a tool error response for your model."""

    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(message)


def _catalogue():
    return json.loads(Path(__file__).with_name("hotels.json").read_text(encoding="utf-8"))


def _maybe_fail(tool_name):
    if os.environ.get("TRAVEL_MOCK_FAIL_TOOL") == tool_name:
        raise ToolError("UPSTREAM_TIMEOUT", "The mock provider timed out. Please try again later.")


def _date(value):
    if not isinstance(value, str):
        raise ToolError("INVALID_DATE", "Dates must use YYYY-MM-DD.")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ToolError("INVALID_DATE", "Dates must use YYYY-MM-DD and be valid calendar dates.") from None
    if parsed.isoformat() != value:
        raise ToolError("INVALID_DATE", "Dates must use YYYY-MM-DD.")
    return parsed


def _stay(check_in, check_out, adults):
    start, end = _date(check_in), _date(check_out)
    if end <= start:
        raise ToolError("INVALID_STAY", "Check-out must be after check-in.")
    if start < date(2027, 1, 10) or end > date(2027, 2, 1):
        raise ToolError("OUTSIDE_FIXTURE", "Use stays from 2027-01-10 through 2027-01-31, with check-out by 2027-02-01.")
    if type(adults) is not int or not 1 <= adults <= 4:
        raise ToolError("INVALID_GUESTS", "Adults must be an integer from 1 to 4.")
    return start, end


def _available(hotel, start, end, adults):
    nights = {(start + timedelta(days=i)).isoformat() for i in range((end - start).days)}
    return adults <= hotel["max_adults"] and not nights.intersection(hotel["unavailable_nights"])


def _hotel_rate(hotel_id, rate_id):
    hotel = next((item for item in _catalogue() if item["hotel_id"] == hotel_id), None)
    if hotel is None:
        raise ToolError("UNKNOWN_HOTEL", "Hotel ID was not found.")
    if rate_id != hotel["rate_id"]:
        raise ToolError("UNKNOWN_RATE", "Rate ID does not belong to this hotel.")
    return hotel


def search_availability(destination, check_in, check_out, adults):
    """Return available single-room rates. Budget filtering belongs in the assistant."""
    _maybe_fail("search_availability")
    start, end = _stay(check_in, check_out, adults)
    if not isinstance(destination, str) or not destination.strip():
        raise ToolError("INVALID_DESTINATION", "Provide a destination.")
    matches = []
    for hotel in _catalogue():
        if hotel["destination"].casefold() != destination.strip().casefold():
            continue
        if _available(hotel, start, end, adults):
            matches.append({key: hotel[key] for key in (
                "hotel_id", "rate_id", "name", "destination", "nightly_rate_inr", "max_adults"
            )})
    return {"currency": "INR", "check_in": check_in, "check_out": check_out,
            "adults": adults, "results": matches}


def calculate_quote(hotel_id, rate_id, check_in, check_out, adults):
    """Return an authoritative quote with fictional fixture taxes and fees."""
    _maybe_fail("calculate_quote")
    start, end = _stay(check_in, check_out, adults)
    hotel = _hotel_rate(hotel_id, rate_id)
    if not _available(hotel, start, end, adults):
        raise ToolError("NOT_AVAILABLE", "This room is unavailable for the requested stay or guest count.")
    nights = (end - start).days
    subtotal = nights * hotel["nightly_rate_inr"]
    # Fixture rates are multiples of INR 100, so this calculation is exact.
    tax = subtotal * 12 // 100
    fee = 200
    return {"hotel_id": hotel_id, "rate_id": rate_id, "hotel_name": hotel["name"],
            "currency": "INR", "check_in": check_in, "check_out": check_out,
            "adults": adults, "rooms": 1, "nights": nights,
            "nightly_rate_inr": hotel["nightly_rate_inr"], "room_subtotal_inr": subtotal,
            "tax_inr": tax, "booking_fee_inr": fee, "total_inr": subtotal + tax + fee}


def get_cancellation_policy(hotel_id, rate_id, check_in):
    """Return the policy for this rate and check-in date; times use Asia/Kolkata."""
    _maybe_fail("get_cancellation_policy")
    hotel = _hotel_rate(hotel_id, rate_id)
    start = _date(check_in)
    if not date(2027, 1, 10) <= start <= date(2027, 1, 31):
        raise ToolError("OUTSIDE_FIXTURE", "Use a check-in date from 2027-01-10 through 2027-01-31.")
    days = hotel["free_cancel_days_before"]
    deadline = None if days is None else f"{(start - timedelta(days=days)).isoformat()}T18:00:00+05:30"
    policy = (
        "This rate is non-refundable. Cancellation forfeits the full quoted total."
        if deadline is None else
        f"Cancel at or before {deadline} for a full refund of the quoted total. "
        "After that deadline, cancellation forfeits the full quoted total."
    )
    return {"hotel_id": hotel_id, "rate_id": rate_id, "check_in": check_in,
            "timezone": "Asia/Kolkata", "free_cancellation_deadline": deadline, "policy": policy}


TOOL_FUNCTIONS = {
    "search_availability": search_availability,
    "calculate_quote": calculate_quote,
    "get_cancellation_policy": get_cancellation_policy,
}
