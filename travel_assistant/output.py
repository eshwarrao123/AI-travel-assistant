"""Grounded response formatter for verified, partial, and failed hotel results."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from travel_assistant.session import HotelVerificationRecord, SessionState

try:
    ASIA_KOLKATA = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:  # Windows without tzdata fallback
    ASIA_KOLKATA = timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")


def format_cancellation_deadline(deadline: str | None) -> str:
    """Format cancellation deadline accurately in Asia/Kolkata or state non-refundable."""
    if deadline is None:
        return "Non-refundable (cancellation forfeits the full quoted total)."
    dt = datetime.fromisoformat(deadline).astimezone(ASIA_KOLKATA)
    return f"Free cancellation until {dt.strftime('%Y-%m-%d %H:%M')} Asia/Kolkata ({dt.isoformat()})"


def classify_candidate_status(record: HotelVerificationRecord) -> str:
    """Classify candidate into one of the five explicit verification states."""
    if not record.budget_qualified:
        return "available_over_budget"
    if record.has_failure:
        return "failed_or_incomplete"
    if record.is_verified:
        return "verified_recommendation"
    if record.is_quoted:
        return "quoted"
    return "budget_qualified"


def format_candidate_summary(record: HotelVerificationRecord) -> str:
    """Format a single hotel candidate using only grounded tool-verified facts."""
    status = classify_candidate_status(record)
    lines = [
        f"{record.hotel_name} ({record.destination}) [{status}]",
        f"  Nightly room rate: INR {record.nightly_rate_inr:,}",
    ]

    if record.quote is not None:
        q = record.quote
        lines.append(
            f"  Stay quote ({q['nights']} night(s)): "
            f"Room subtotal INR {q['room_subtotal_inr']:,} + "
            f"Tax INR {q['tax_inr']:,} + "
            f"Booking fee INR {q['booking_fee_inr']:,} = "
            f"Total INR {q['total_inr']:,}"
        )
    elif record.quote_error is not None:
        lines.append(
            f"  Quote unavailable ({record.quote_error['code']}): {record.quote_error['message']}"
        )
    elif record.budget_qualified and record.has_policy:
        lines.append(
            "  Stay quote: Not retrieved / unavailable (not verified; excluded from verified recommendations)."
        )

    if record.policy is not None:
        lines.append(
            f"  Cancellation: {format_cancellation_deadline(record.policy.get('free_cancellation_deadline'))}"
        )
    elif record.policy_error is not None:
        lines.append(
            f"  Cancellation policy unavailable ({record.policy_error['code']}): "
            f"{record.policy_error['message']}"
        )
    elif record.budget_qualified and record.is_quoted:
        lines.append(
            "  Cancellation policy: Not retrieved / unavailable (not verified; excluded from verified recommendations)."
        )

    return "\n".join(lines)


def format_session_summary(session: SessionState) -> str:
    """Format all candidates in the active session without inventing missing details."""
    candidates = session.get_all_candidates()
    if not candidates:
        return "No availability results in the current session."

    sections: list[str] = []
    if session.nightly_budget_inr is not None:
        sections.append(
            f"Budget rule: INR {session.nightly_budget_inr:,} per night (room price before taxes and fees)."
        )

    for candidate in candidates:
        sections.append(format_candidate_summary(candidate))

    return "\n\n".join(sections)
