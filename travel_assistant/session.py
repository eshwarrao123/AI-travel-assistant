"""Session state, ID provenance, post-search budget filtering, and verified results."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from travel_assistant.llm_client import ChatMessage
from travel_assistant.validation import (
    validate_adults,
    validate_budget,
    validate_destination,
    validate_iso_date,
    validate_stay_dates,
)


def _normalize_destination(value: str) -> str:
    return value.strip().casefold()


@dataclass(frozen=True)
class BudgetFilterResult:
    """Outcome of deterministic post-search nightly budget filtering."""

    raw_count: int
    budget_inr: int | float | None
    eligible_results: list[dict[str, Any]]
    excluded_results: list[dict[str, Any]]

    @property
    def eligible_pairs(self) -> set[tuple[str, str]]:
        return {(item["hotel_id"], item["rate_id"]) for item in self.eligible_results}


def apply_budget_filter(
    raw_results: list[dict[str, Any]],
    nightly_budget_inr: int | float | None,
) -> BudgetFilterResult:
    """Filter availability results deterministically by nightly_rate_inr (before taxes/fees)."""
    copied = deepcopy(raw_results)
    if nightly_budget_inr is None:
        return BudgetFilterResult(
            raw_count=len(copied),
            budget_inr=None,
            eligible_results=copied,
            excluded_results=[],
        )
    eligible = [item for item in copied if item["nightly_rate_inr"] <= nightly_budget_inr]
    excluded = [item for item in copied if item["nightly_rate_inr"] > nightly_budget_inr]
    return BudgetFilterResult(
        raw_count=len(copied),
        budget_inr=nightly_budget_inr,
        eligible_results=eligible,
        excluded_results=excluded,
    )


@dataclass
class SearchRecord:
    """Provenance record for one successful search_availability execution."""

    search_id: str
    destination: str
    check_in: str
    check_out: str
    adults: int
    raw_results: list[dict[str, Any]]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def identity(self) -> tuple[str, str, str, int]:
        return (_normalize_destination(self.destination), self.check_in, self.check_out, self.adults)

    @property
    def hotel_rate_pairs(self) -> set[tuple[str, str]]:
        return {(item["hotel_id"], item["rate_id"]) for item in self.raw_results}

    def matches_identity(
        self, destination: str, check_in: str, check_out: str, adults: int
    ) -> bool:
        return self.identity == (_normalize_destination(destination), check_in, check_out, adults)

    def matches_quote_stay(self, check_in: str, check_out: str, adults: int) -> bool:
        return (self.check_in, self.check_out, self.adults) == (check_in, check_out, adults)

    def matches_check_in(self, check_in: str) -> bool:
        return self.check_in == check_in

    def find_hotel(self, hotel_id: str, rate_id: str) -> dict[str, Any] | None:
        for item in self.raw_results:
            if item["hotel_id"] == hotel_id and item["rate_id"] == rate_id:
                return item
        return None


@dataclass
class HotelVerificationRecord:
    """Structured verification state for a single candidate hotel/rate pair."""

    hotel_id: str
    rate_id: str
    hotel_name: str
    destination: str
    nightly_rate_inr: int
    budget_qualified: bool
    quote: dict[str, Any] | None = None
    quote_error: dict[str, str] | None = None
    policy: dict[str, Any] | None = None
    policy_error: dict[str, str] | None = None

    @property
    def is_quoted(self) -> bool:
        return self.quote is not None

    @property
    def has_policy(self) -> bool:
        return self.policy is not None

    @property
    def is_verified(self) -> bool:
        return self.budget_qualified and self.quote is not None and self.policy is not None

    @property
    def has_failure(self) -> bool:
        return self.quote_error is not None or self.policy_error is not None


class SessionState:
    """In-memory session state tracking preferences, messages, ID provenance, and verified results."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id: str = session_id or f"session-{uuid4().hex[:12]}"
        self.destination: str | None = None
        self.check_in: str | None = None
        self.check_out: str | None = None
        self.adults: int | None = None
        self.nightly_budget_inr: int | float | None = None

        self.messages: list[ChatMessage] = []
        self.search_records: list[SearchRecord] = []
        self.active_search_id: str | None = None
        self.candidates: dict[tuple[str, str], HotelVerificationRecord] = {}
        self.last_budget_filter: BudgetFilterResult | None = None
        self.tool_call_id_map: dict[str, str | None] = {}
        self._call_seq: int = 0

    def register_tool_call_id(self, provider_call_id: Any) -> tuple[str, str | None]:
        """Assign a session-unique internal call_id and retain original provider ID mapping."""
        original_id = (
            provider_call_id.strip()
            if isinstance(provider_call_id, str) and provider_call_id.strip()
            else None
        )
        if original_id is not None and original_id not in self.tool_call_id_map:
            internal_id = original_id
        elif original_id is None:
            self._call_seq += 1
            while f"call-{self._call_seq}" in self.tool_call_id_map:
                self._call_seq += 1
            internal_id = f"call-{self._call_seq}"
        else:
            self._call_seq += 1
            while f"{original_id}__dup{self._call_seq}" in self.tool_call_id_map:
                self._call_seq += 1
            internal_id = f"{original_id}__dup{self._call_seq}"

        self.tool_call_id_map[internal_id] = original_id
        return internal_id, original_id

    def get_original_call_id(self, internal_call_id: str) -> str | None:
        """Look up the original provider-supplied ID (or None) for an internal call_id."""
        return self.tool_call_id_map.get(internal_call_id)

    @property
    def active_search(self) -> SearchRecord | None:
        if self.active_search_id is None:
            return None
        for record in reversed(self.search_records):
            if record.search_id == self.active_search_id:
                return record
        return None

    def missing_search_fields(self) -> list[str]:
        """Return essential fields still required before running search_availability."""
        missing: list[str] = []
        if not self.destination:
            missing.append("destination")
        if not self.check_in:
            missing.append("check_in")
        if not self.check_out:
            missing.append("check_out")
        if self.adults is None:
            missing.append("adults")
        return missing

    def _active_matches_preferences(self, record: SearchRecord) -> bool:
        if self.destination is not None and _normalize_destination(self.destination) != _normalize_destination(record.destination):
            return False
        if self.check_in is not None and self.check_in != record.check_in:
            return False
        if self.check_out is not None and self.check_out != record.check_out:
            return False
        if self.adults is not None and self.adults != record.adults:
            return False
        return True

    def _build_candidates_from_record(self, record: SearchRecord) -> None:
        filter_result = apply_budget_filter(record.raw_results, self.nightly_budget_inr)
        self.last_budget_filter = filter_result
        eligible_pairs = filter_result.eligible_pairs
        self.candidates = {}
        for item in record.raw_results:
            pair = (item["hotel_id"], item["rate_id"])
            self.candidates[pair] = HotelVerificationRecord(
                hotel_id=item["hotel_id"],
                rate_id=item["rate_id"],
                hotel_name=item["name"],
                destination=item["destination"],
                nightly_rate_inr=item["nightly_rate_inr"],
                budget_qualified=(pair in eligible_pairs),
            )

    def update_preferences(
        self,
        *,
        destination: str | None = None,
        check_in: str | None = None,
        check_out: str | None = None,
        adults: int | None = None,
        nightly_budget_inr: int | float | None = None,
        clear_budget: bool = False,
    ) -> None:
        """Retain or update customer details, invalidating stale search only when search identity changes."""
        new_destination = self.destination if destination is None else validate_destination(destination)
        if check_in is not None:
            validate_iso_date(check_in)
        if check_out is not None:
            validate_iso_date(check_out)
        new_check_in = self.check_in if check_in is None else check_in
        new_check_out = self.check_out if check_out is None else check_out
        if new_check_in is not None and new_check_out is not None and (
            check_in is not None or check_out is not None
        ):
            validate_stay_dates(new_check_in, new_check_out)
        new_adults = self.adults if adults is None else validate_adults(adults)

        search_identity_changed = (
            (_normalize_destination(new_destination) if new_destination else None)
            != (_normalize_destination(self.destination) if self.destination else None)
            or new_check_in != self.check_in
            or new_check_out != self.check_out
            or new_adults != self.adults
        )

        self.destination = new_destination
        self.check_in = new_check_in
        self.check_out = new_check_out
        self.adults = new_adults

        if search_identity_changed:
            # Check if an earlier search already matches the full new identity? No, invalidate active
            # search when criteria change so stale results cannot be reused.
            self.active_search_id = None
            self.candidates = {}
            self.last_budget_filter = None

        if clear_budget:
            self.update_budget(None)
        elif nightly_budget_inr is not None:
            self.update_budget(nightly_budget_inr)

    def update_budget(self, nightly_budget_inr: int | float | None) -> BudgetFilterResult | None:
        """Update nightly budget without invalidating matching raw availability results."""
        validated = None if nightly_budget_inr is None else validate_budget(nightly_budget_inr)
        self.nightly_budget_inr = validated

        record = self.active_search
        if record is None or not self._active_matches_preferences(record):
            return None

        filter_result = apply_budget_filter(record.raw_results, self.nightly_budget_inr)
        self.last_budget_filter = filter_result
        eligible_pairs = filter_result.eligible_pairs

        for pair, candidate in self.candidates.items():
            candidate.budget_qualified = pair in eligible_pairs
        return filter_result

    def record_search_result(
        self,
        *,
        destination: str,
        check_in: str,
        check_out: str,
        adults: int,
        raw_results: list[dict[str, Any]],
        nightly_budget_inr: int | float | None = None,
    ) -> tuple[SearchRecord, BudgetFilterResult]:
        """Store a successful availability search and set its exact active budget constraint."""
        self.destination = destination
        self.check_in = check_in
        self.check_out = check_out
        self.adults = adults
        self.nightly_budget_inr = (
            None if nightly_budget_inr is None else validate_budget(nightly_budget_inr)
        )

        search_id = f"search-{len(self.search_records) + 1}"
        record = SearchRecord(
            search_id=search_id,
            destination=destination,
            check_in=check_in,
            check_out=check_out,
            adults=adults,
            raw_results=deepcopy(raw_results),
        )
        self.search_records.append(record)
        self.active_search_id = search_id
        self._build_candidates_from_record(record)
        assert self.last_budget_filter is not None
        return record, self.last_budget_filter

    def validate_provenance(
        self,
        *,
        tool_name: str,
        hotel_id: str,
        rate_id: str,
        check_in: str,
        check_out: str | None = None,
        adults: int | None = None,
    ) -> tuple[bool, str | None, str | None]:
        """Verify hotel/rate IDs originated from the active matching search and meet budget."""
        record = self.active_search
        if record is None or not self._active_matches_preferences(record):
            return (
                False,
                "PROVENANCE_ERROR",
                "No active matching availability search exists for the current stay criteria.",
            )

        if tool_name == "calculate_quote":
            if check_out is None or adults is None or not record.matches_quote_stay(
                check_in, check_out, adults
            ):
                return (
                    False,
                    "PROVENANCE_ERROR",
                    "Quote request stay details do not match the active availability search.",
                )
        elif tool_name == "get_cancellation_policy":
            if not record.matches_check_in(check_in):
                return (
                    False,
                    "PROVENANCE_ERROR",
                    "Cancellation policy check-in date does not match the active availability search.",
                )

        pair = (hotel_id, rate_id)
        if pair not in record.hotel_rate_pairs:
            return (
                False,
                "PROVENANCE_ERROR",
                "Hotel ID and rate ID pair did not originate from the active availability search.",
            )

        candidate = self.candidates.get(pair)
        if candidate is not None and not candidate.budget_qualified:
            return (
                False,
                "BUDGET_INELIGIBLE",
                "Selected hotel rate exceeds the active nightly budget.",
            )

        return True, None, None

    def record_quote_success(
        self, hotel_id: str, rate_id: str, quote: dict[str, Any]
    ) -> None:
        candidate = self.candidates.get((hotel_id, rate_id))
        if candidate is None:
            return
        q_hotel_id = quote.get("hotel_id")
        q_rate_id = quote.get("rate_id")
        q_check_in = quote.get("check_in")
        active_record = self.active_search
        if (
            (q_hotel_id is not None and q_hotel_id != hotel_id)
            or (q_rate_id is not None and q_rate_id != rate_id)
            or (
                active_record is not None
                and q_check_in is not None
                and q_check_in != active_record.check_in
            )
        ):
            self.record_quote_failure(
                hotel_id,
                rate_id,
                "PROVENANCE_ERROR",
                "Quote payload identifiers do not match the requested hotel, rate, or stay.",
            )
            return
        candidate.quote = deepcopy(quote)
        candidate.quote_error = None

    def record_quote_failure(
        self, hotel_id: str, rate_id: str, code: str, message: str
    ) -> None:
        candidate = self.candidates.get((hotel_id, rate_id))
        if candidate is not None:
            candidate.quote = None
            candidate.quote_error = {"code": code, "message": message}

    def record_policy_success(
        self, hotel_id: str, rate_id: str, policy: dict[str, Any]
    ) -> None:
        candidate = self.candidates.get((hotel_id, rate_id))
        if candidate is None:
            return
        p_hotel_id = policy.get("hotel_id")
        p_rate_id = policy.get("rate_id")
        p_check_in = policy.get("check_in")
        active_record = self.active_search
        if (
            (p_hotel_id is not None and p_hotel_id != hotel_id)
            or (p_rate_id is not None and p_rate_id != rate_id)
            or (
                active_record is not None
                and p_check_in is not None
                and p_check_in != active_record.check_in
            )
        ):
            self.record_policy_failure(
                hotel_id,
                rate_id,
                "PROVENANCE_ERROR",
                "Cancellation policy payload identifiers do not match the requested hotel, rate, or stay.",
            )
            return
        candidate.policy = deepcopy(policy)
        candidate.policy_error = None

    def record_policy_failure(
        self, hotel_id: str, rate_id: str, code: str, message: str
    ) -> None:
        candidate = self.candidates.get((hotel_id, rate_id))
        if candidate is not None:
            candidate.policy = None
            candidate.policy_error = {"code": code, "message": message}

    def get_verified_recommendations(self) -> list[HotelVerificationRecord]:
        return [c for c in self.candidates.values() if c.is_verified]

    def get_incomplete_candidates(self) -> list[HotelVerificationRecord]:
        """Return budget-qualified candidates missing a paired quote or policy attempt."""
        return [
            c
            for c in self.candidates.values()
            if c.budget_qualified
            and (
                (c.is_quoted and not c.has_policy and c.policy_error is None)
                or (c.has_policy and not c.is_quoted and c.quote_error is None)
            )
        ]

    def get_policy_failed_candidates(self) -> list[HotelVerificationRecord]:
        """Return budget-qualified candidates whose cancellation policy lookup failed."""
        return [
            c
            for c in self.candidates.values()
            if c.budget_qualified and c.policy_error is not None
        ]

    def get_budget_qualified_candidates(self) -> list[HotelVerificationRecord]:
        return [c for c in self.candidates.values() if c.budget_qualified]

    def get_all_candidates(self) -> list[HotelVerificationRecord]:
        return list(self.candidates.values())
