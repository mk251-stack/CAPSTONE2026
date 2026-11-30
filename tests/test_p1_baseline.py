"""Numerical checks for P1 and shared impact recovery."""

import math
import unittest
from collections import Counter
from decimal import Decimal

from src.simulation import DayScenario, Order, OrderSide
from src.strategies.p1_baseline import (
    generate_schedule,
    remaining_impact,
    run_p1,
)


class TestP1(unittest.TestCase):

    def test_recovery(self):
        # One impact of 0.6 cents/share followed by no new impacts.
        history = [0.6] + [0.0] * 6
        expected_values = [0, 0.5, 0.4, 0.3, 0.2, 0.1, 0]

        for t, expected in enumerate(expected_values):
            self.assertAlmostEqual(
                remaining_impact(t, history),
                expected,
            )

    def test_first_bucket_and_signed_old_impact(self):
        scenario = DayScenario(
            (
                (
                    Order(
                        "b", "F1-01", 0,
                        OrderSide.BUY, 900,
                    ),
                ),
                (
                    Order(
                        "s", "F2-01", 1,
                        OrderSide.SELL, 100,
                    ),
                ),
            )
        )

        buckets, trades = run_p1(scenario)

        # First buyer: $2.70 fee + $5.40 current impact.
        self.assertAlmostEqual(
            trades[0]["fee_dollars"], 2.7
        )
        self.assertAlmostEqual(
            trades[0]["current_impact_cost_dollars"], 5.4
        )
        self.assertAlmostEqual(
            buckets[0]["total_cost_dollars"], 8.1
        )

        # Previous buy impact is 0.6 cents/share.
        # One bucket later, 5/6 remains: 0.5 cents/share.
        self.assertAlmostEqual(
            buckets[1]["old_impact"], 0.5
        )

        # The seller benefits from that elevated price.
        self.assertAlmostEqual(
            trades[1]["old_impact_cost_dollars"], -0.5
        )

        # Seller: $0.30 fee + $0.20 current impact - $0.50 old.
        self.assertAlmostEqual(
            trades[1]["total_cost_dollars"], 0
        )

    def test_overlap_and_no_internal_matching(self):
        scenario = DayScenario(
            (
                (
                    Order(
                        "a", "F1-01", 0,
                        OrderSide.BUY, 400,
                    ),
                    Order(
                        "b", "F1-01", 0,
                        OrderSide.BUY, 500,
                    ),
                    Order(
                        "c", "F2-01", 0,
                        OrderSide.SELL, 400,
                    ),
                ),
            )
        )

        buckets, trades = run_p1(scenario)

        # The two buy pieces belong to one trader.
        self.assertEqual(len(trades), 2)

        # Both sides trade externally; they are not internally netted.
        self.assertEqual(
            buckets[0]["external_buy_shares"], 900
        )
        self.assertEqual(
            buckets[0]["external_sell_shares"], 400
        )

        # Aggregate impact: 0.02 * (sqrt(900) - sqrt(400)).
        self.assertAlmostEqual(
            buckets[0]["new_impact"], 0.2
        )

        # Current buyer impact uses its combined 900 shares.
        self.assertAlmostEqual(
            trades[0]["current_impact_cost_dollars"], 5.4
        )

    def test_full_day_and_reproducible_inputs(self):
        originals, scenario = generate_schedule(42)

        self.assertEqual(
            (originals, scenario),
            generate_schedule(42),
        )
        self.assertEqual(len(originals), 191)
        self.assertEqual(
            len({row["pod_id"] for row in originals}),
            50,
        )
        self.assertEqual(
            len(scenario.orders_by_interval),
            78,
        )

        self.assertEqual(
            Counter(
                row["trader_type"] for row in originals
            ),
            dict(
                F1=96, F2=48, M1=30,
                M2=10, S1=4, S2=3,
            ),
        )

        by_id = {
            row["original_order_id"]: row
            for row in originals
        }
        completed = {
            key: Decimal(0) for key in by_id
        }

        for t, slot in enumerate(
            scenario.orders_by_interval
        ):
            for order in slot:
                key = order.order_id.rsplit(
                    ":piece-", 1
                )[0]
                original = by_id[key]

                self.assertTrue(
                    original["start_bucket"]
                    <= t + 1
                    < original["start_bucket"]
                    + original["window_slots"]
                )

                completed[key] += order.quantity

        for key, original in by_id.items():
            self.assertLessEqual(
                abs(
                    completed[key]
                    - original["quantity"]
                ),
                Decimal("1e-12"),
            )

            if original["trader_type"] == "S1":
                self.assertLessEqual(
                    original["start_bucket"], 39
                )

            if original["trader_type"] == "S2":
                self.assertLessEqual(
                    original["start_bucket"], 12
                )
                self.assertEqual(
                    original["start_bucket"]
                    + original["window_slots"] - 1,
                    78,
                )

        buckets, trades = run_p1(scenario)

        quantity = math.fsum(
            float(row["quantity"])
            for row in originals
        )

        self.assertAlmostEqual(
            math.fsum(
                row["fee_dollars"]
                for row in buckets
            ),
            quantity * 0.003,
        )

        for row in trades:
            self.assertAlmostEqual(
                row["total_cost_dollars"],
                row["fee_dollars"]
                + row["current_impact_cost_dollars"]
                + row["old_impact_cost_dollars"],
            )


if __name__ == "__main__":
    unittest.main()
