"""Tests for deterministic post-search nightly budget filtering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from travel_assistant.logging_config import ToolExecutionLogger
from travel_assistant.session import SessionState
from travel_assistant.tool_executor import ToolExecutor


class TestBudgetFiltering(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.session = SessionState(session_id="test-budget")
        self.logger = ToolExecutionLogger(
            session_id=self.session.session_id, log_dir=Path(self._tmp.name)
        )
        self.executor = ToolExecutor(session=self.session, logger=self.logger)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_inr_6000_produces_two_qualified_goa_results(self) -> None:
        res = self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 6000,
            },
        )
        self.assertTrue(res.ok)
        assert res.data is not None
        self.assertEqual(res.data["raw_result_count"], 3)
        self.assertEqual(res.data["over_budget_count"], 1)
        qualified_ids = [item["hotel_id"] for item in res.data["results"]]
        self.assertEqual(qualified_ids, ["GOA-101", "GOA-103"])

        # Original raw results remain preserved on the SearchRecord.
        active = self.session.active_search
        assert active is not None
        self.assertEqual(len(active.raw_results), 3)

    def test_inr_3000_produces_zero_qualified_results_but_preserves_raw_search(self) -> None:
        res = self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 3000,
            },
        )
        self.assertTrue(res.ok)
        assert res.data is not None
        self.assertEqual(res.data["raw_result_count"], 3)
        self.assertEqual(res.data["over_budget_count"], 3)
        self.assertEqual(res.data["results"], [])
        self.assertEqual(self.session.get_budget_qualified_candidates(), [])
        assert self.session.active_search is not None
        self.assertEqual(len(self.session.active_search.raw_results), 3)

    def test_above_budget_candidate_cannot_proceed_to_complete_recommendation(self) -> None:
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
        # Seabreeze Retreat is 6200/night (> 6000)
        res_quote = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-102",
                "rate_id": "GOA-102-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertFalse(res_quote.ok)
        self.assertEqual(res_quote.error_code, "BUDGET_INELIGIBLE")
        self.assertEqual(self.session.get_verified_recommendations(), [])

    def test_nightly_budget_compares_nightly_rate_not_stay_total(self) -> None:
        # Palm Grove is 4500/night; 2-night total with tax+fee is 10280 > 4500.
        # Nightly budget 4500 must still qualify Palm Grove!
        res = self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 4500,
            },
        )
        self.assertTrue(res.ok)
        assert res.data is not None
        self.assertEqual([r["hotel_id"] for r in res.data["results"]], ["GOA-101", "GOA-103"])

        q = self.executor.execute(
            "calculate_quote",
            {
                "hotel_id": "GOA-101",
                "rate_id": "GOA-101-FLEX",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
            },
        )
        self.assertTrue(q.ok)
        assert q.data is not None
        self.assertEqual(q.data["total_inr"], 10280)

    def test_budget_only_change_reapplies_filter_without_invalidating_search(self) -> None:
        self.executor.execute(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 3000,
            },
        )
        search_id_before = self.session.active_search_id
        self.assertEqual(len(self.session.get_budget_qualified_candidates()), 0)

        # Increase budget to 6000 -> reuses same search record and yields 2 candidates.
        reapplied = self.session.update_budget(6000)
        assert reapplied is not None
        self.assertEqual(self.session.active_search_id, search_id_before)
        self.assertEqual(
            [c.hotel_id for c in self.session.get_budget_qualified_candidates()],
            ["GOA-101", "GOA-103"],
        )

        # Quote & policy for Palm Grove -> verified at 6000.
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
        self.assertEqual([v.hotel_id for v in self.session.get_verified_recommendations()], ["GOA-101"])

        # Lower budget to 4000 -> Palm Grove (4500) is no longer verified/qualified; search remains active.
        self.session.update_budget(4000)
        self.assertEqual(self.session.active_search_id, search_id_before)
        self.assertEqual(
            [c.hotel_id for c in self.session.get_budget_qualified_candidates()],
            ["GOA-103"],
        )
        self.assertEqual(self.session.get_verified_recommendations(), [])


if __name__ == "__main__":
    unittest.main()
