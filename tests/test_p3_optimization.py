"""Checks for P3 rolling-horizon optimization."""

import math
import unittest
from unittest import mock

import numpy as np

from experiments.p1_experiments import summarize_run
from src.simulation import DayScenario, Order, OrderSide
from src.strategies import p1_baseline
from src.strategies.p1_baseline import generate_schedule
from src.strategies.p2_netting import run_p2
from src.strategies.p3_optimization import (
    memory_weights,
    original_orders,
    plan_external_trades,
    plan_objective,
    run_p3,
)


def day(*buckets):
    return DayScenario(tuple(tuple(b) for b in buckets))


def order(oid, pod, t, side, qty):
    return Order(oid, pod, t, OrderSide(side), qty)


EXAMPLE = [
    order("b1", "F1-01", 0, "buy", 300),
    order("b2", "F1-02", 0, "buy", 200),
    order("s1", "F2-01", 0, "sell", 400),
]


def total(buckets, key="total_cost_dollars"):
    return math.fsum(b[key] for b in buckets)


def external(buckets):
    return np.array([b["external_buy_shares"] - b["external_sell_shares"] for b in buckets])


class TestPlanner(unittest.TestCase):

    def test_memory_weights_match_team_rule(self):
        w = memory_weights(p1_baseline.remaining_impact, 78)
        np.testing.assert_allclose(w, [5 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6])

    def test_gradient_matches_finite_differences(self):
        # The analytic gradient inside the planner is checked indirectly: the
        # optimum must not be improved by small feasible moves.
        rng = np.random.default_rng(0)
        j_hist = rng.normal(0, 1, 12)
        w = np.array([5, 4, 3, 2, 1]) / 6
        x, status, cost = plan_external_trades(3000.0, j_hist, w, 0.3, 0.02)
        self.assertEqual(status, "optimal")
        self.assertAlmostEqual(x.sum(), 3000.0, places=6)
        for _ in range(50):
            i, k = rng.choice(12, 2, replace=False)
            d = rng.normal(0, 1)
            y = x.copy()
            y[i] += d
            y[k] -= d
            self.assertGreaterEqual(plan_objective(y, j_hist, w, 0.3, 0.02), cost - 1e-6)

    def test_no_memory_no_history_spreads_evenly(self):
        x, _, _ = plan_external_trades(1000.0, np.zeros(10), np.array([]), 0.3, 0.02)
        np.testing.assert_allclose(x, np.full(10, 100.0), rtol=1e-4)

    def test_plan_never_worse_than_even_split(self):
        rng = np.random.default_rng(1)
        w = np.array([5, 4, 3, 2, 1]) / 6
        for _ in range(20):
            n = int(rng.integers(2, 40))
            j = rng.normal(0, 2, n)
            X = float(rng.normal(0, 5000))
            x, _, cost = plan_external_trades(X, j, w, 0.3, 0.02)
            self.assertAlmostEqual(x.sum(), X, delta=1e-6 * max(1, abs(X)))
            self.assertLessEqual(cost, plan_objective(np.full(n, X / n), j, w, 0.3, 0.02) + 1e-9)


class TestP3(unittest.TestCase):

    def test_one_interval_example_matches_p2(self):
        # With a single interval the desk must trade the 100-share net now.
        buckets, _ = run_p3(day(EXAMPLE))
        self.assertAlmostEqual(buckets[0]["external_buy_shares"], 100)
        self.assertAlmostEqual(total(buckets), 0.50)

    def test_example_in_full_day_is_cheaper_than_p2(self):
        scenario = day(EXAMPLE, *[[] for _ in range(77)])
        p3, trades = run_p3(scenario)
        self.assertLess(total(p3), total(run_p2(scenario)[0]))
        self.assertAlmostEqual(external(p3).sum(), 100)
        self.assertAlmostEqual(p3[-1]["desk_inventory_end"], 0, places=6)
        self.assertAlmostEqual(math.fsum(r["total_cost_dollars"] for r in trades), total(p3))

    def test_simulated_day_reconciles_and_meets_deadlines(self):
        originals, scenario = generate_schedule(7, 0.5)
        buckets, trades = run_p3(scenario)
        quantity = math.fsum(float(o["quantity"]) for o in originals)
        summarize_run(buckets, trades, scenario, 100.0, quantity)  # raises on failure
        self.assertTrue(all(b["solver_status"] in ("optimal", "ok") for b in buckets))
        self.assertAlmostEqual(buckets[-1]["desk_inventory_end"], 0, places=6)
        filled = {}
        for r in trades:
            self.assertGreaterEqual(r["bucket"], r["arrival_bucket"])
            self.assertLessEqual(r["bucket"], r["deadline_bucket"])
            filled[r["original_order_id"]] = filled.get(r["original_order_id"], 0) + r["quantity"]
        for o in originals:
            self.assertLess(abs(filled[o["original_order_id"]] - o["quantity"]), 1e-12)

    def test_original_orders_rebuilt_from_pieces(self):
        originals, scenario = generate_schedule(3, 0.5)
        rebuilt = {o.order_id: o for o in original_orders(scenario)}
        self.assertEqual(len(rebuilt), len(originals))
        for o in originals:
            r = rebuilt[o["original_order_id"]]
            self.assertEqual(r.arrival + 1, o["start_bucket"])
            self.assertEqual(r.deadline - r.arrival + 1, o["window_slots"])
            self.assertLess(abs(r.quantity - o["quantity"]), 1e-12)

    def test_future_orders_are_not_anticipated(self):
        _, scenario = generate_schedule(11, 0.5)
        cutoff = 30
        late = {o.order_id for o in original_orders(scenario) if o.arrival > cutoff}
        truncated = DayScenario(tuple(
            tuple(p for p in slot if p.order_id.rsplit(":piece-", 1)[0] not in late)
            for slot in scenario.orders_by_interval
        ))
        full, _ = run_p3(scenario)
        cut, _ = run_p3(truncated)
        np.testing.assert_allclose(external(full)[: cutoff + 1], external(cut)[: cutoff + 1])
        self.assertFalse(np.allclose(external(full), external(cut)))

    def test_fill_rule_does_not_change_trades_or_cost(self):
        _, scenario = generate_schedule(5, 0.5)
        a, ta = run_p3(scenario, fill="arrival")
        s, ts = run_p3(scenario, fill="schedule")
        # Same problem in exact arithmetic; only rounding in the sums differs,
        # which a nonconvex local solver can amplify slightly.
        self.assertLess(np.abs(external(a) - external(s)).max(), 0.01 * np.abs(external(a)).max())
        self.assertLess(abs(total(a) - total(s)), 1e-3 * total(a))
        self.assertTrue(all(r["bucket"] == r["arrival_bucket"] for r in ta))

    def test_reads_cost_parameters_at_call_time(self):
        scenario = day(EXAMPLE)
        with mock.patch.object(p1_baseline, "FEE", 0.6):
            buckets, _ = run_p3(scenario)
        self.assertAlmostEqual(buckets[0]["fee_dollars"], 0.60)


if __name__ == "__main__":
    unittest.main()
