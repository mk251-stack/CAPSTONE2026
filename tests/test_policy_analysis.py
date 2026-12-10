"""The analysis handles any set of policies, a chosen baseline, and P3-style outputs.

A stand-in "P3" (P2 plus fake inventory, solver and order fields) checks the
three-model path before the real optimizer exists.
"""

import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from experiments import p2_analysis as A
from src.strategies.p1_baseline import TYPES, generate_schedule
from src.strategies.p2_netting import run_p2


def fake_p3(scenario):
    """P2's results with 20% less current impact (fees unchanged, so the runner's
    fee check still holds), plus the extra fields P3 is expected to report."""
    buckets, trades = run_p2(scenario)
    for row in buckets + trades:
        row["current_impact_cost_dollars"] *= 0.8
        row["total_cost_dollars"] = (row["fee_dollars"] + row["current_impact_cost_dollars"]
                                     + row["old_impact_cost_dollars"])
    for i, b in enumerate(buckets):
        b["desk_inventory_end"] = 0.0 if i == len(buckets) - 1 else float(10 * (i % 3))
        b["solve_seconds"] = 0.5
        b["solver_status"] = "optimal"
    for tr in trades:
        tr["original_order_id"] = f"{tr['pod_id']}-{tr['bucket'] // 10}"
        tr["arrival_bucket"] = max(1, tr["bucket"] - 2)
        tr["deadline_bucket"] = tr["bucket"]
    return buckets, trades


def synthetic(days=30):
    """Daily and type tables for P1, P2 and the stand-in P3 on the baseline case."""
    daily, types = [], []
    for seed in range(1, days + 1):
        p1 = 4000 + 10 * seed
        for pol, cost, rate in (("P1", p1, 0.0), ("P2", p1 * 0.7, 0.67), ("P3", p1 * 0.6, 0.75)):
            daily.append(dict(case="baseline", seed=seed, policy=pol, status="ok", total_cost_dollars=cost,
                              fee_dollars=cost * 0.3, current_impact_cost_dollars=cost * 0.5,
                              old_impact_cost_dollars=cost * 0.2, cost_basis_points=cost / 4000,
                              netting_rate=rate, external_shares=400_000 * (1 - rate)))
            for kind, *_ in TYPES:
                types.append(dict(case="baseline", seed=seed, policy=pol, trader_type=kind,
                                  scheduled_shares=1000.0, cost_dollars=cost / len(TYPES)))
    return pd.DataFrame(daily), pd.DataFrame(types)


class TestPolicyAnalysis(unittest.TestCase):

    def test_paired_savings_use_the_chosen_baseline(self):
        daily, _ = synthetic()
        s = A.paired(daily, "P2", "P3", "baseline")
        self.assertEqual(len(s), 30)
        expected = (daily[daily.policy == "P2"].total_cost_dollars.values
                    - daily[daily.policy == "P3"].total_cost_dollars.values)
        self.assertTrue(all(math.isclose(a, b) for a, b in zip(s.values, expected)))

    def test_metric_table_reports_savings_against_baseline_and_p1(self):
        daily, types = synthetic()
        m = A.metric_table(daily, types, ["P1", "P2", "P3"], baseline="P2").set_index("policy")
        self.assertIn("savings_vs_P2", m.columns)
        self.assertIn("savings_vs_P1", m.columns)
        self.assertGreater(m.loc["P3", "savings_vs_P2"], 0)
        self.assertEqual(m.loc["P3", "days_cheaper_than_P2_pct"], 100.0)
        self.assertEqual(m.loc["P3", "types_worse_than_P2"], "none")

    def test_three_model_figures_are_written(self):
        daily, types = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            A.fig_components(daily, out, ["P1", "P2", "P3"])
            A.fig_savings_hist(daily, out, "P2", "P3")
            A.fig_savings_by_case(daily, out, ["P1", "P2", "P3"], "P1")
            A.fig_types(types, out, ["P1", "P2", "P3"])
            names = {p.name for p in out.iterdir()}
        self.assertIn("2_savings_distribution_P2_vs_P3.png", names)
        self.assertEqual(len(names), 4)

    def test_p3_style_fields_feed_desk_metrics_and_figures(self):
        A.register_runner("P3", fake_p3)
        try:
            runs = A.bucket_runs(2, ["P2", "P3"])
            extras = A.desk_extras(runs).set_index("policy")
            self.assertEqual(extras.loc["P3", "end_inventory"].tolist(), [0.0, 0.0])
            self.assertTrue((extras.loc["P3", "failed_solves"] == 0).all())
            self.assertTrue((extras.loc["P3", "deadline_misses"] == 0).all())
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                self.assertTrue(A.fig_inventory(runs, out))
                self.assertTrue(A.fig_fill_delay(A.fill_delays(runs), out))
                self.assertTrue(A.fig_solve_time(runs, out))
                A.fig_intraday(A.intraday(2, ["P2", "P3"], runs), out)
        finally:
            A.RUNNERS.pop("P3", None)

    def test_p2_has_no_p3_fields_so_p3_figures_are_skipped(self):
        runs = A.bucket_runs(1, ["P1", "P2"])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(A.fig_inventory(runs, Path(tmp)))
            self.assertFalse(A.fig_solve_time(runs, Path(tmp)))

    def test_schedule_is_shared(self):
        a = generate_schedule(3, 0.5)[0]
        b = generate_schedule(3, 0.5)[0]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
