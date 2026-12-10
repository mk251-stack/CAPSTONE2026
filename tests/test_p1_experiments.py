"""Checks of statistical reporting and the shared comparison interface."""

import math
import unittest

from experiments.p1_experiments import (
    describe,
    fingerprint,
    p1_adapter,
    summarize_run,
)
from src.strategies.p1_baseline import (
    generate_schedule,
    run_p1,
)


class TestP1Experiments(unittest.TestCase):

    def test_adapter_preserves_the_existing_p1_results(self):
        originals, scenario = generate_schedule(4)

        self.assertEqual(
            p1_adapter(originals, scenario, 100),
            run_p1(scenario, 100),
        )

    def test_confidence_interval_uses_day_to_day_sd(self):
        row = describe([1, 2, 3])

        self.assertEqual(row["n"], 3)
        self.assertEqual(row["mean"], 2)
        self.assertEqual(row["sd"], 1)

        self.assertAlmostEqual(
            row["ci95_low"],
            2 - 1.96 / math.sqrt(3),
        )
        self.assertAlmostEqual(
            row["ci95_high"],
            2 + 1.96 / math.sqrt(3),
        )

    def test_single_run_has_no_claimed_confidence_interval(self):
        self.assertIsNone(
            describe([2])["ci95_low"]
        )
        self.assertEqual(
            describe([])["n"],
            0,
        )

    def test_fingerprint_identifies_same_input(self):
        originals, _ = generate_schedule(4)

        self.assertEqual(
            fingerprint(originals),
            fingerprint(generate_schedule(4)[0]),
        )

        self.assertNotEqual(
            fingerprint(originals),
            fingerprint(generate_schedule(5)[0]),
        )

    def test_common_bps_denominator_and_p1_no_matching(self):
        originals, scenario = generate_schedule(4)
        buckets, trades = run_p1(scenario)

        quantity = math.fsum(
            float(row["quantity"])
            for row in originals
        )

        row = summarize_run(
            buckets,
            trades,
            scenario,
            100,
            quantity,
        )

        self.assertEqual(
            row["netting_rate"],
            0,
        )

        self.assertAlmostEqual(
            row["external_shares"],
            quantity,
        )

        self.assertAlmostEqual(
            row["cost_basis_points"],
            10000
            * row["total_cost_dollars"]
            / (quantity * 100),
        )

    def test_bad_bucket_cost_is_rejected(self):
        originals, scenario = generate_schedule(4)
        buckets, trades = run_p1(scenario)

        # Deliberately introduce an accounting error.
        buckets[0]["total_cost_dollars"] += 1

        quantity = math.fsum(
            float(row["quantity"])
            for row in originals
        )

        with self.assertRaises(AssertionError):
            summarize_run(
                buckets,
                trades,
                scenario,
                100,
                quantity,
            )

    def test_missing_bucket_is_rejected(self):
        originals, scenario = generate_schedule(4)
        buckets, trades = run_p1(scenario)

        quantity = math.fsum(
            float(row["quantity"])
            for row in originals
        )

        with self.assertRaises(AssertionError):
            summarize_run(
                buckets[:-1],
                trades,
                scenario,
                100,
                quantity,
            )


if __name__ == "__main__":
    unittest.main()
