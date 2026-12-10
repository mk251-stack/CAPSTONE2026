"""Numerical checks for P2 schedule netting."""

import math
import unittest

from experiments.p1_experiments import summarize_run
from src.simulation import DayScenario, Order, OrderSide
from src.strategies.p1_baseline import generate_schedule, run_p1
from src.strategies.p2_netting import run_p2


def day(*buckets):
    return DayScenario(tuple(tuple(b) for b in buckets))


def order(oid, pod, t, side, qty):
    return Order(oid, pod, t, OrderSide(side), qty)


# Two buyers (300 and 200 shares) and one seller (400 shares) in one bucket.
EXAMPLE = day([
    order("b1", "F1-01", 0, "buy", 300),
    order("b2", "F1-02", 0, "buy", 200),
    order("s1", "F2-01", 0, "sell", 400),
])


class TestP2(unittest.TestCase):

    def test_worked_example_costs_fifty_cents(self):
        buckets, _ = run_p2(EXAMPLE)
        row = buckets[0]
        self.assertAlmostEqual(row["matched_shares_one_side"], 400)
        self.assertAlmostEqual(row["external_buy_shares"], 100)
        self.assertAlmostEqual(row["external_sell_shares"], 0)
        self.assertAlmostEqual(row["fee_dollars"], 0.30)
        self.assertAlmostEqual(row["current_impact_cost_dollars"], 0.20)
        self.assertAlmostEqual(row["total_cost_dollars"], 0.50)

    def test_fully_offsetting_bucket_is_free(self):
        buckets, trades = run_p2(day([
            order("b", "F1-01", 0, "buy", 250),
            order("s", "F1-02", 0, "sell", 250),
        ]))
        self.assertEqual(buckets[0]["total_cost_dollars"], 0.0)
        self.assertEqual(buckets[0]["new_impact"], 0.0)
        self.assertTrue(all(r["total_cost_dollars"] == 0 for r in trades))

    def test_single_trader_matches_p1(self):
        scenario = day([order("b", "F1-01", 0, "buy", 900)], [order("c", "F1-01", 1, "buy", 400)])
        p1, _ = run_p1(scenario)
        p2, _ = run_p2(scenario)
        for a, b in zip(p1, p2):
            self.assertAlmostEqual(a["total_cost_dollars"], b["total_cost_dollars"])
            self.assertAlmostEqual(a["new_impact"], b["new_impact"])

    def test_old_impact_charges_buyers_and_credits_sellers(self):
        buckets, _ = run_p2(day(
            [order("b", "F1-01", 0, "buy", 100)],
            [order("s", "F1-02", 1, "sell", 100)],
        ))
        # G(0) = 0.02 * 10 = 0.2 cents; J(1) = 5/6 * 0.2.
        self.assertAlmostEqual(buckets[1]["old_impact"], 0.2 * 5 / 6)
        self.assertAlmostEqual(buckets[1]["old_impact_cost_dollars"], -100 * 0.2 * 5 / 6 / 100)

    def test_allocation_goes_to_excess_side_and_reconciles(self):
        buckets, trades = run_p2(EXAMPLE)
        by_pod = {r["pod_id"]: r for r in trades}
        self.assertEqual(by_pod["F2-01"]["total_cost_dollars"], 0.0)
        self.assertAlmostEqual(by_pod["F1-01"]["total_cost_dollars"], 0.30)
        self.assertAlmostEqual(by_pod["F1-02"]["total_cost_dollars"], 0.20)
        self.assertAlmostEqual(
            math.fsum(r["total_cost_dollars"] for r in trades),
            buckets[0]["total_cost_dollars"],
        )

    def test_generated_day_passes_the_shared_checks(self):
        originals, scenario = generate_schedule(seed=7, cv=0.5)
        shares = math.fsum(float(o["quantity"]) for o in originals)
        buckets, trades = run_p2(scenario)
        result = summarize_run(buckets, trades, scenario, 100.0, shares)
        self.assertTrue(0 < result["netting_rate"] < 1)
        self.assertLess(result["external_shares"], shares)
        self.assertTrue(all(r["desk_inventory_end"] == 0 for r in buckets))


if __name__ == "__main__":
    unittest.main()
