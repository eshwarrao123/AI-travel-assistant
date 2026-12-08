"""Tests for session state, stale-result invalidation, verified results, and output formatting."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.output import (
    classify_candidate_status,
    format_cancellation_deadline,
    format_session_summary,
)
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor
from travel_assistant.validation import ValidationError


class TestSessionAndVerifiedResults(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.session = SessionState(session_id="test-session")
        self.logger = ToolExecutionLogger(
            session_id=self.session.session_id, log_dir=Path(self._tmp.name)
        )
        self.executor = ToolExecutor(session=self.session, logger=self.logger)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_follow_up_retains_previous_details(self) -> None:
        self.session.update_preferences(destination="Goa", adults=2)
        self.assertEqual(self.session.missing_search_fields(), ["check_in", "check_out"])

        self.session.update_preferences(check_in="2027-01-12", check_out="2027-01-14")
        self.assertEqual(self.session.destination, "Goa")
        self.assertEqual(self.session.adults, 2)
        self.assertEqual(self.session.missing_search_fields(), [])

    def test_updated_dates_do_not_reuse_old_search_results(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.session.update_preferences(check_in="2027-01-15", check_out="2027-01-17")
        self.assertIsNone(self.session.active_search_id)

        stale_quote = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertFalse(stale_quote.ok)
        self.assertEqual(stale_quote.error_code, "PROVENANCE_ERROR")

    def test_updated_destination_does_not_reuse_old_search_results(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.session.update_preferences(destination="Jaipur")
        self.assertIsNone(self.session.active_search_id)

        stale_policy = self.executor.execute(
            "get_cancellation_policy",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
            },
        )
        self.assertFalse(stale_policy.ok)
        self.assertEqual(stale_policy.error_code, "PROVENANCE_ERROR")

    def test_both_quote_and_policy_produce_verified_result(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 6000,
            },
        )
        self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertEqual(self.session.get_verified_recommendations(), [])
        cand = self.session.candidates[("GOA-101", "GOA-101-FLEX")]
        self.assertEqual(classify_candidate_status(cand), "quoted")

        self.executor.execute(
            "get_cancellation_policy",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
            },
        )
        verified = self.session.get_verified_recommendations()
        self.assertEqual([v.hotel_id for v in verified], ["GOA-101"])
        self.assertEqual(classify_candidate_status(cand), "verified_recommendation")

        summary = format_session_summary(self.session)
        self.assertIn("Palm Grove Stay", summary)
        self.assertIn("10,280", summary)
        self.assertIn("2027-01-09 18:00 Asia/Kolkata", summary)
        self.assertIn("available_over_budget", summary)

    def test_quote_failure_prevents_completion_and_invents_nothing(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 6000,
            },
        )
        with patch.dict(os.environ, {"TRAVEL_MOCK_FAIL_TOOL": "calculate_quote"}):
            self.executor.execute(
                "calculate_quote",
                {
                    "hotel_id": "GOA-101",
                    "rate_id": "GOA-101-FLEX",
                    "check_in": "2027-01-12",
                    "check_out": "2027-01-14",
                    "adults": 2,
                },
            )
        self.executor.execute(
            "get_cancellation_policy",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
            },
        )
        self.assertEqual(self.session.get_verified_recommendations(), [])
        cand = self.session.candidates[("GOA-101", "GOA-101-FLEX")]
        self.assertEqual(classify_candidate_status(cand), "failed_or_incomplete")
        self.assertIsNone(cand.quote)
        self.assertIsNotNone(cand.quote_error)
        summary = format_session_summary(self.session)
        self.assertIn("Quote unavailable (UPSTREAM_TIMEOUT)", summary)
        self.assertNotIn("Total INR", summary)

    def test_policy_failure_prevents_completion_and_invents_nothing(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 6000,
            },
        )
        self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        with patch.dict(os.environ, {"TRAVEL_MOCK_FAIL_TOOL": "get_cancellation_policy"}):
            self.executor.execute(
                "get_cancellation_policy",
                {
                    "hotel_id": "GOA-101",
                    "rate_id": "GOA-101-FLEX",
                    "check_in": "2027-01-12",
                },
            )
        self.assertEqual(self.session.get_verified_recommendations(), [])
        cand = self.session.candidates[("GOA-101", "GOA-101-FLEX")]
        self.assertEqual(classify_candidate_status(cand), "failed_or_incomplete")
        self.assertIsNone(cand.policy)
        self.assertIsNotNone(cand.policy_error)
        summary = format_session_summary(self.session)
        self.assertIn("Cancellation policy unavailable (UPSTREAM_TIMEOUT)", summary)

    def test_format_cancellation_deadline_non_refundable_and_kolkata(self) -> None:
        self.assertIn("Non-refundable", format_cancellation_deadline(None))
        formatted = format_cancellation_deadline("2027-01-09T18:00:00+05:30")
        self.assertIn("2027-01-09 18:00 Asia/Kolkata", formatted)

    def test_partial_date_validation_and_legitimate_incremental_updates(self) -> None:
        with self.assertRaises(ValidationError) as ctx_in:
            self.session.update_preferences(check_in="2027-02-30")
        self.assertEqual(ctx_in.exception.code, "INVALID_DATE")
        self.assertIsNone(self.session.check_in)

        with self.assertRaises(ValidationError) as ctx_out:
            self.session.update_preferences(check_out="2027/01/14")
        self.assertEqual(ctx_out.exception.code, "INVALID_DATE")
        self.assertIsNone(self.session.check_out)

        # Valid single check-in preserved without requiring check-out yet
        self.session.update_preferences(check_in="2027-01-12")
        self.assertEqual(self.session.check_in, "2027-01-12")
        self.assertIsNone(self.session.check_out)

        # Invalid stay order rejected once check-out is supplied
        with self.assertRaises(ValidationError) as ctx_order:
            self.session.update_preferences(check_out="2027-01-10")
        self.assertEqual(ctx_order.exception.code, "INVALID_STAY")
        self.assertIsNone(self.session.check_out)

        # Valid check-out completes stay
        self.session.update_preferences(check_out="2027-01-14")
        self.assertEqual(self.session.check_out, "2027-01-14")

    def test_individual_stay_criteria_changes_and_session_isolation(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        # Check-in change invalidates active search
        self.session.update_preferences(check_in="2027-01-13", check_out="2027-01-14")
        self.assertIsNone(self.session.active_search_id)

        # Re-search, then change check-out only
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-13",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.session.update_preferences(check_out="2027-01-15")
        self.assertIsNone(self.session.active_search_id)

        # Re-search, then change adults count
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-13",
                "check_out": "2027-01-15",
                "adults": 2,
            },
        )
        self.session.update_preferences(adults=3)
        self.assertIsNone(self.session.active_search_id)

        # Separate SessionState cannot authorize IDs from another session
        other_session = SessionState(session_id="other-session")
        valid_other, err_code, _ = other_session.validate_provenance(
            tool_name="calculate_quote",
            hotel_id="GOA-101",
            rate_id="GOA-101-FLEX",
            check_in="2027-01-13",
            check_out="2027-01-15",
            adults=2,
        )
        self.assertFalse(valid_other)
        self.assertEqual(err_code, "PROVENANCE_ERROR")

    def test_new_unbudgeted_record_search_result_clears_previous_budget(self) -> None:
        self.session.record_search_result(
            destination="Goa",
            check_in="2027-01-12",
            check_out="2027-01-14",
            adults=2,
            raw_results=[
                {
                    "hotel_id": "GOA-101",
                    "rate_id": "GOA-101-FLEX",
                    "name": "Palm Grove Stay",
                    "destination": "Goa",
                    "nightly_rate_inr": 4500,
                    "max_adults": 2,
                }
            ],
            nightly_budget_inr=3000,
        )
        self.assertEqual(self.session.nightly_budget_inr, 3000)
        self.assertEqual(self.session.get_budget_qualified_candidates(), [])

        _, filter_res = self.session.record_search_result(
            destination="Jaipur",
            check_in="2027-01-12",
            check_out="2027-01-14",
            adults=2,
            raw_results=[
                {
                    "hotel_id": "JAI-101",
                    "rate_id": "JAI-101-FLEX",
                    "name": "Courtyard Haveli",
                    "destination": "Jaipur",
                    "nightly_rate_inr": 4200,
                    "max_adults": 2,
                }
            ],
            nightly_budget_inr=None,
        )
        self.assertIsNone(self.session.nightly_budget_inr)
        self.assertIsNone(filter_res.budget_inr)
        self.assertEqual([c.hotel_id for c in self.session.get_budget_qualified_candidates()], ["JAI-101"])


if __name__ == "__main__":
    unittest.main()
