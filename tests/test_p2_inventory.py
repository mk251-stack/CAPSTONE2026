"""P2 with desk inventory: nests P2, never goes short, ends flat, and reconciles."""

import math
import unittest
from decimal import Decimal
from types import SimpleNamespace

from src.simulation import OrderSide
from src.strategies.p1_baseline import generate_schedule
from src.strategies.p2_inventory import band, run_p2_inventory
from src.strategies.p2_netting import run_p2


def order(pod, side, qty):
    sign = 1 if side is OrderSide.BUY else -1
    return SimpleNamespace(pod_id=pod, side=side, quantity=Decimal(qty), signed_quantity=Decimal(sign * qty))


def day(*buckets):
    return SimpleNamespace(orders_by_interval=[list(b) for b in buckets])


B, S = OrderSide.BUY, OrderSide.SELL


class TestP2Inventory(unittest.TestCase):

    def test_zero_limit_is_p2(self):
        scenario = generate_schedule(7, 0.5)[1]
        a, ta = run_p2(scenario)
        b, tb = run_p2_inventory(scenario, limit=0)
        for ra, rb in zip(a, b):
            for k in ("external_buy_shares", "external_sell_shares", "total_cost_dollars", "matched_shares_one_side"):
                self.assertTrue(math.isclose(ra[k], rb[k], abs_tol=1e-9), k)
        for ra, rb in zip(ta, tb):
            self.assertTrue(math.isclose(ra["total_cost_dollars"], rb["total_cost_dollars"], abs_tol=1e-12))

    def test_seller_then_buyer_is_crossed_at_no_cost(self):
        # A seller now, a buyer next bucket: the desk holds 100 shares for one bucket.
        scenario = day([order("F1-01", S, 100)], [order("F2-01", B, 100)], [])
        buckets, trades = run_p2_inventory(scenario, limit=500, unwind=1)
        self.assertEqual([r["desk_inventory_end"] for r in buckets], [100.0, 0.0, 0.0])
        self.assertEqual(sum(r["external_buy_shares"] + r["external_sell_shares"] for r in buckets), 0.0)
        self.assertEqual(sum(r["total_cost_dollars"] for r in buckets), 0.0)
        self.assertEqual(sum(r["matched_shares_one_side"] for r in buckets), 100.0)

    def test_buyer_first_goes_to_the_exchange_because_no_short(self):
        scenario = day([order("F2-01", B, 100)], [order("F1-01", S, 100)], [])
        buckets, _ = run_p2_inventory(scenario, limit=500, unwind=1)
        self.assertEqual(buckets[0]["external_buy_shares"], 100.0)
        self.assertEqual(buckets[0]["desk_inventory_end"], 0.0)

    def test_never_short_never_above_limit_and_flat_at_close(self):
        scenario = generate_schedule(3, 0.5)[1]
        buckets, trades = run_p2_inventory(scenario, limit=4000, unwind=6)
        for r in buckets:
            self.assertGreaterEqual(r["desk_inventory_end"], 0.0)
            self.assertLessEqual(r["desk_inventory_end"], r["position_limit"] + 1e-9)
        self.assertEqual(buckets[-1]["desk_inventory_end"], 0.0)
        net = sum(r["external_buy_shares"] - r["external_sell_shares"] for r in buckets)
        demand = sum(float(o.signed_quantity) for slot in scenario.orders_by_interval for o in slot)
        self.assertTrue(math.isclose(net, demand, abs_tol=1e-6))
        self.assertTrue(math.isclose(sum(r["total_cost_dollars"] for r in buckets),
                                     sum(r["total_cost_dollars"] for r in trades), rel_tol=1e-10))

    def test_cost_with_no_same_side_trader_is_shared_over_the_day(self):
        scenario = day([order("F1-01", S, 300)], [order("F2-01", B, 50)])
        buckets, trades = run_p2_inventory(scenario, limit=1000, unwind=0)
        self.assertGreater(buckets[-1]["external_sell_shares"], 0)
        self.assertTrue(math.isclose(sum(r["total_cost_dollars"] for r in buckets),
                                     sum(r["total_cost_dollars"] for r in trades), rel_tol=1e-12))

    def test_matched_shares_are_never_negative_and_add_up(self):
        for seed in (1, 2, 3):
            buckets, _ = run_p2_inventory(generate_schedule(seed, 0.5)[1], limit=10000)
            self.assertTrue(all(r["matched_shares_one_side"] >= 0 for r in buckets))
            for r in buckets:
                gross = r["scheduled_buy_shares"] + r["scheduled_sell_shares"]
                self.assertLessEqual(r["matched_shares_one_side"], gross / 2 + 1e-9)
            gross = sum(r["scheduled_buy_shares"] + r["scheduled_sell_shares"] for r in buckets)
            external = sum(r["external_buy_shares"] + r["external_sell_shares"] for r in buckets)
            self.assertTrue(math.isclose(2 * sum(r["matched_shares_one_side"] for r in buckets),
                                         gross - external, rel_tol=1e-9, abs_tol=1e-6))

    def test_band_shrinks_to_zero(self):
        self.assertEqual(band(78, 78, 5000, 6), 0.0)
        self.assertEqual(band(75, 78, 5000, 6), 2500.0)
        self.assertEqual(band(10, 78, 5000, 6), 5000.0)

    def test_runner_accepts_it_unchanged(self):
        from experiments import p1_experiments as runner
        from experiments import p2_inventory_experiments as E
        originals, scenario = generate_schedule(5, 0.5)
        expected = sum(float(o.quantity) for slot in scenario.orders_by_interval for o in slot)
        buckets, trades = E.p2_inv_adapter(originals, scenario, 100.0)
        result = runner.summarize_run(buckets, trades, scenario, 100.0, expected)
        self.assertTrue(math.isclose(result["total_cost_dollars"], sum(r["total_cost_dollars"] for r in buckets)))
        self.assertGreater(result["netting_rate"], 0.67)


if __name__ == "__main__":
    unittest.main()
