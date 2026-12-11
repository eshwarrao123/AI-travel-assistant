"""Unit tests for deterministic input validation and model-facing tool schemas."""

from __future__ import annotations

import unittest

from travel_assistant.tool_schemas import ALLOWED_TOOL_NAMES, get_tool_schema_map, get_tool_schemas
from travel_assistant.validation import (
    ExtractedDateRange,
    ValidationError,
    extract_unambiguous_date_range,
    prevalidate_stay_date_range,
    validate_adults,
    validate_budget,
    validate_check_in_date,
    validate_destination,
    validate_iso_date,
    validate_stay_dates,
    validate_tool_arguments,
)


class TestValidation(unittest.TestCase):
    def test_valid_dates_and_boundary_stay(self) -> None:
        start, end = validate_stay_dates("2027-01-12", "2027-01-14")
        self.assertEqual(start.isoformat(), "2027-01-12")
        self.assertEqual(end.isoformat(), "2027-01-14")

        b_start, b_end = validate_stay_dates("2027-01-10", "2027-02-01")
        self.assertEqual(b_start.isoformat(), "2027-01-10")
        self.assertEqual(b_end.isoformat(), "2027-02-01")

    def test_invalid_date_format(self) -> None:
        bad_dates = [
            "2027/01/12",
            "12-01-2027",
            "2027-1-12",
            "2027-02-30",
            "not-a-date",
            20270112,
            None,
        ]
        for value in bad_dates:
            with self.subTest(value=value):
                with self.assertRaises(ValidationError) as ctx:
                    validate_iso_date(value)
                self.assertEqual(ctx.exception.code, "INVALID_DATE")

    def test_checkout_before_or_equal_checkin(self) -> None:
        for check_in, check_out in [("2027-01-14", "2027-01-12"), ("2027-01-12", "2027-01-12")]:
            with self.subTest(check_in=check_in, check_out=check_out):
                with self.assertRaises(ValidationError) as ctx:
                    validate_stay_dates(check_in, check_out)
                self.assertEqual(ctx.exception.code, "INVALID_STAY")

    def test_unsupported_date_range(self) -> None:
        with self.assertRaises(ValidationError) as ctx_early:
            validate_stay_dates("2027-01-09", "2027-01-12")
        self.assertEqual(ctx_early.exception.code, "OUTSIDE_FIXTURE")

        with self.assertRaises(ValidationError) as ctx_late:
            validate_stay_dates("2027-01-30", "2027-02-02")
        self.assertEqual(ctx_late.exception.code, "OUTSIDE_FIXTURE")

        with self.assertRaises(ValidationError) as ctx_policy:
            validate_check_in_date("2027-02-01")
        self.assertEqual(ctx_policy.exception.code, "OUTSIDE_FIXTURE")

    def test_valid_and_invalid_adult_count(self) -> None:
        for count in (1, 2, 3, 4):
            self.assertEqual(validate_adults(count), count)

        for bad in (0, 5, -1, "2", 2.0, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError) as ctx:
                    validate_adults(bad)
                self.assertEqual(ctx.exception.code, "INVALID_GUESTS")

    def test_boolean_guest_count_rejected(self) -> None:
        for value in (True, False):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError) as ctx:
                    validate_adults(value)
                self.assertEqual(ctx.exception.code, "INVALID_GUESTS")

    def test_invalid_budget(self) -> None:
        self.assertEqual(validate_budget(6000), 6000)
        self.assertEqual(validate_budget(4500.5), 4500.5)

        for bad in (0, -100, True, False, "6000", float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError) as ctx:
                    validate_budget(bad)
                self.assertEqual(ctx.exception.code, "INVALID_BUDGET")

    def test_destination_validation(self) -> None:
        self.assertEqual(validate_destination("  Goa "), "Goa")
        for bad in ("", "   ", None, 123):
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError) as ctx:
                    validate_destination(bad)
                self.assertEqual(ctx.exception.code, "INVALID_DESTINATION")

    def test_tool_schemas_and_argument_separation(self) -> None:
        schemas = get_tool_schemas()
        self.assertEqual([s["name"] for s in schemas], list(ALLOWED_TOOL_NAMES))
        schema_map = get_tool_schema_map()
        for name in ALLOWED_TOOL_NAMES:
            self.assertFalse(schema_map[name]["parameters"]["additionalProperties"])

        self.assertIn(
            "max_nightly_budget_inr",
            schema_map["search_availability"]["parameters"]["properties"],
        )

        tool_args, constraints = validate_tool_arguments(
            "search_availability",
            {
                "destination": "Goa",
                "check_in": "2027-01-12",
                "check_out": "2027-01-14",
                "adults": 2,
                "max_nightly_budget_inr": 6000,
            },
        )
        self.assertNotIn("max_nightly_budget_inr", tool_args)
        self.assertEqual(constraints, {"max_nightly_budget_inr": 6000})

        with self.assertRaises(ValidationError) as ctx_extra:
            validate_tool_arguments(
                "calculate_quote",
                {
                    "hotel_id": "GOA-101",
                    "rate_id": "GOA-101-FLEX",
                    "check_in": "2027-01-12",
                    "check_out": "2027-01-14",
                    "adults": 2,
                    "unexpected": True,
                },
            )
        self.assertEqual(ctx_extra.exception.code, "INVALID_ARGUMENTS")

    def test_extract_and_prevalidate_date_ranges(self) -> None:
        # Full natural-language date pair (invalid ordering)
        ext_nl, err_nl = prevalidate_stay_date_range(
            "Find a hotel in Goa for two adults from 15 January 2027 to 12 January 2027."
        )
        self.assertEqual(
            ext_nl,
            ExtractedDateRange(check_in_raw="2027-01-15", check_out_raw="2027-01-12", unambiguous=True),
        )
        assert err_nl is not None
        self.assertEqual(err_nl.code, "INVALID_STAY")

        # Full natural-language with until / between / MDY
        for prompt, exp_in, exp_out in [
            ("Stay from 15 Jan 2027 until 12 Jan 2027.", "2027-01-15", "2027-01-12"),
            ("Between January 15, 2027 and January 12, 2027 in Goa.", "2027-01-15", "2027-01-12"),
            ("30 January to 1 February 2027 in Goa.", "2027-01-30", "2027-02-01"),
        ]:
            ext = extract_unambiguous_date_range(prompt)
            assert ext is not None
            self.assertEqual((ext.check_in_raw, ext.check_out_raw, ext.unambiguous), (exp_in, exp_out, True))

        # ISO date pair
        ext_iso, err_iso = prevalidate_stay_date_range("Check 2027-01-15 to 2027-01-12 in Goa")
        self.assertEqual(
            ext_iso,
            ExtractedDateRange(check_in_raw="2027-01-15", check_out_raw="2027-01-12", unambiguous=True),
        )
        assert err_iso is not None
        self.assertEqual(err_iso.code, "INVALID_STAY")

        # Compact same-month valid range
        ext_compact, err_compact = prevalidate_stay_date_range("12 to 14 January 2027.")
        self.assertEqual(
            ext_compact,
            ExtractedDateRange(check_in_raw="2027-01-12", check_out_raw="2027-01-14", unambiguous=True),
        )
        self.assertIsNone(err_compact)

        # Invalid calendar date
        ext_cal, err_cal = prevalidate_stay_date_range("From 30 February 2027 to 2 March 2027.")
        assert ext_cal is not None and err_cal is not None
        self.assertEqual(err_cal.code, "INVALID_DATE")

        # Unsupported fixture range
        ext_oob, err_oob = prevalidate_stay_date_range("Stay from 12 to 14 January 2026.")
        assert ext_oob is not None and err_oob is not None
        self.assertEqual(err_oob.code, "OUTSIDE_FIXTURE")

        # Ambiguous wording is NOT rejected by deterministic pre-validation
        for ambiguous_msg in [
            "Find a hotel in Goa from 15 to 12.",
            "Find a hotel in Goa from 15 January to 12 January.",
            "Compare 2027-01-12 to 2027-01-14 and 2027-01-20 to 2027-01-22.",
            "Goa for 2 adults next weekend under INR 6,000.",
        ]:
            with self.subTest(ambiguous_msg=ambiguous_msg):
                ext_amb, err_amb = prevalidate_stay_date_range(ambiguous_msg)
                self.assertIsNone(err_amb)
                if ext_amb is not None:
                    self.assertFalse(ext_amb.unambiguous)


if __name__ == "__main__":
    unittest.main()
