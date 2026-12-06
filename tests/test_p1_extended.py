"""Additional numerical and accounting checks for the P1 baseline."""

import copy
import math
import unittest
from collections import defaultdict
from decimal import Decimal

from src.simulation import DayScenario, Order, OrderSide
from src.strategies.p1_baseline import (
    FEE,
    TYPES,
    generate_schedule,
    remaining_impact,
    run_p1,
)


class TestP1Extended(unittest.TestCase):

    def test_empty_day_has_zero_cost_and_volume(self):
        scenario = DayScenario(
            tuple(() for _ in range(78))
        )
        buckets, trades = run_p1(scenario)

        self.assertEqual(len(buckets), 78)
        self.assertEqual(trades, [])

        for row in buckets:
            for key in (
                "external_buy_shares",
                "external_sell_shares",
                "new_impact",
                "old_impact",
                "total_cost_dollars",
                "fee_dollars",
            ):
                self.assertEqual(row[key], 0)

    def test_one_day_direction_and_equal_pieces(self):
        originals, scenario = generate_schedule(71)

        directions = defaultdict(set)
        pieces = defaultdict(list)

        for slot in scenario.orders_by_interval:
            for order in slot:
                directions[order.pod_id].add(order.side)

                original_id = order.order_id.split(
                    ":piece-"
                )[0]
                pieces[original_id].append(order)

        self.assertEqual(len(directions), 50)

        self.assertTrue(
            all(
                len(sides) == 1
                for sides in directions.values()
            )
        )

        for row in originals:
            group = pieces[row["original_order_id"]]

            # All pieces of an original order have equal quantity.
            self.assertEqual(
                len({order.quantity for order in group}),
                1,
            )

            # Pieces execute in every prescribed bucket.
            self.assertEqual(
                [order.interval + 1 for order in group],
                list(
                    range(
                        row["start_bucket"],
                        row["start_bucket"]
                        + row["window_slots"],
                    )
                ),
            )

    def test_empty_buckets_keep_recovering(self):
        slots = [[] for _ in range(8)]

        slots[0] = [
            Order(
                "first",
                "F1-01",
                0,
                OrderSide.BUY,
                900,
            )
        ]

        slots[6] = [
            Order(
                "later",
                "F1-01",
                6,
                OrderSide.BUY,
                100,
            )
        ]

        scenario = DayScenario(
            tuple(tuple(slot) for slot in slots)
        )
        buckets, _ = run_p1(scenario)

        expected_values = [
            0, 0.5, 0.4, 0.3, 0.2, 0.1, 0
        ]

        for t, expected in enumerate(expected_values):
            self.assertAlmostEqual(
                buckets[t]["old_impact"],
                expected,
            )

        self.assertAlmostEqual(
            buckets[6]["old_impact_cost_dollars"],
            0,
        )

    def test_overlapping_impacts_use_separate_ages(self):
        self.assertAlmostEqual(
            remaining_impact(2, [0.2, -0.12]),
            (4 / 6) * 0.2 + (5 / 6) * -0.12,
        )

    def test_negative_old_impact_benefits_buyer(self):
        scenario = DayScenario(
            (
                (
                    Order(
                        "sell",
                        "F1-01",
                        0,
                        OrderSide.SELL,
                        900,
                    ),
                ),
                (
                    Order(
                        "buy",
                        "F2-01",
                        1,
                        OrderSide.BUY,
                        100,
                    ),
                ),
            )
        )

        buckets, trades = run_p1(scenario)

        self.assertAlmostEqual(
            buckets[1]["old_impact"],
            -0.5,
        )

        self.assertAlmostEqual(
            trades[1]["old_impact_cost_dollars"],
            -0.5,
        )

    def test_zero_net_does_not_remove_p1_fees_or_current_cost(self):
        scenario = DayScenario(
            (
                (
                    Order(
                        "buy",
                        "F1-01",
                        0,
                        OrderSide.BUY,
                        100,
                    ),
                    Order(
                        "sell",
                        "F2-01",
                        0,
                        OrderSide.SELL,
                        100,
                    ),
                ),
            )
        )

        buckets, trades = run_p1(scenario)

        self.assertEqual(len(trades), 2)

        self.assertAlmostEqual(
            buckets[0]["new_impact"],
            0,
        )
        self.assertAlmostEqual(
            buckets[0]["fee_dollars"],
            0.6,
        )
        self.assertAlmostEqual(
            buckets[0]["current_impact_cost_dollars"],
            0.4,
        )
        self.assertAlmostEqual(
            buckets[0]["total_cost_dollars"],
            1,
        )

    def test_cents_to_dollars_and_reference_price(self):
        scenario = DayScenario(
            (
                (
                    Order(
                        "one",
                        "F1-01",
                        0,
                        OrderSide.BUY,
                        100,
                    ),
                ),
            )
        )

        rows100, _ = run_p1(scenario, 100)
        rows200, _ = run_p1(scenario, 200)

        self.assertAlmostEqual(
            rows100[0]["fee_dollars"],
            0.3,
        )
        self.assertAlmostEqual(
            rows100[0]["current_impact_cost_dollars"],
            0.2,
        )
        self.assertAlmostEqual(
            rows100[0]["total_cost_dollars"],
            0.5,
        )

        # Reference price changes reported trade value,
        # not our fee/impact execution-cost calculation.
        self.assertEqual(
            rows100[0]["total_cost_dollars"],
            rows200[0]["total_cost_dollars"],
        )
        self.assertEqual(
            rows200[0]["reference_value_dollars"],
            2 * rows100[0]["reference_value_dollars"],
        )

    def test_input_is_unchanged_and_second_run_repeats(self):
        _, scenario = generate_schedule(23)
        before = copy.deepcopy(scenario)

        first = run_p1(scenario)

        self.assertEqual(scenario, before)
        self.assertEqual(first, run_p1(scenario))

    def test_bucket_trader_daily_and_type_costs_reconcile(self):
        _, scenario = generate_schedule(19)
        buckets, trades = run_p1(scenario)

        fields = (
            "fee_dollars",
            "current_impact_cost_dollars",
            "old_impact_cost_dollars",
            "total_cost_dollars",
        )

        for row in buckets:
            current = [
                trade
                for trade in trades
                if trade["bucket"] == row["bucket"]
            ]

            for key in fields:
                self.assertAlmostEqual(
                    row[key],
                    math.fsum(
                        trade[key] for trade in current
                    ),
                )

            self.assertAlmostEqual(
                row["total_cost_dollars"],
                sum(row[key] for key in fields[:3]),
            )

        for key in fields:
            self.assertAlmostEqual(
                math.fsum(row[key] for row in buckets),
                math.fsum(row[key] for row in trades),
            )

        cost_by_type = [
            math.fsum(
                row["total_cost_dollars"]
                for row in trades
                if row["trader_type"] == kind
            )
            for kind, *_ in TYPES
        ]

        self.assertAlmostEqual(
            math.fsum(cost_by_type),
            math.fsum(
                row["total_cost_dollars"]
                for row in buckets
            ),
        )

        volume = math.fsum(
            float(row["quantity"])
            for row in trades
        )

        self.assertAlmostEqual(
            math.fsum(
                row["fee_dollars"]
                for row in trades
            ),
            volume * FEE / 100,
        )

    def test_first_and_last_bucket_fractional_executions(self):
        slots = [[] for _ in range(78)]

        for t in (0, 77):
            slots[t] = [
                Order(
                    f"fraction-{t}",
                    "F2-01",
                    t,
                    OrderSide.BUY,
                    Decimal("1150.5"),
                )
            ]

        scenario = DayScenario(
            tuple(tuple(slot) for slot in slots)
        )

        rows, trades = run_p1(scenario)

        self.assertEqual(
            [row["bucket"] for row in trades],
            [1, 78],
        )
        self.assertEqual(
            sum(row["quantity"] for row in trades),
            Decimal("2301"),
        )
        self.assertEqual(
            rows[77]["old_impact"],
            0,
        )

    def test_rejects_mixed_direction_for_one_pod(self):
        scenario = DayScenario(
            (
                (
                    Order(
                        "b", "pod", 0,
                        OrderSide.BUY, 1,
                    ),
                ),
                (
                    Order(
                        "s", "pod", 1,
                        OrderSide.SELL, 1,
                    ),
                ),
            )
        )

        with self.assertRaises(ValueError):
            run_p1(scenario)

    def test_rejects_invalid_spread_and_price(self):
        for cv in (
            -1,
            float("nan"),
            float("inf"),
        ):
            with self.assertRaises(ValueError):
                generate_schedule(1, cv)

        scenario = DayScenario(((),))

        for price in (
            0,
            -1,
            float("nan"),
            float("inf"),
        ):
            with self.assertRaises(ValueError):
                run_p1(scenario, price)

    def test_distribution_setup_and_variability(self):
        # Verify the implied lognormal moments directly.
        # A finite random sample need not match its target exactly.
        for cv in (0.25, 0.5, 1):
            sigma = math.sqrt(
                math.log1p(cv * cv)
            )

            for _, _, _, _, mean in TYPES:
                mu = (
                    math.log(mean)
                    - sigma * sigma / 2
                )

                self.assertAlmostEqual(
                    math.exp(
                        mu + sigma * sigma / 2
                    ),
                    mean,
                )

            self.assertAlmostEqual(
                math.sqrt(
                    math.expm1(sigma * sigma)
                ),
                cv,
            )

        # At CV=0, quantities equal their type means.
        fixed, _ = generate_schedule(1, 0)

        for row in fixed:
            mean = next(
                setting[4]
                for setting in TYPES
                if setting[0] == row["trader_type"]
            )

            self.assertAlmostEqual(
                float(row["quantity"]),
                mean,
            )


if __name__ == "__main__":
    unittest.main()
