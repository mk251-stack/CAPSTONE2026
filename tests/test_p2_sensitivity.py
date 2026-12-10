"""The sensitivity runs change the cost parameters only while asked, and the team values reproduce the main run."""

import math
import unittest

from experiments import p2_sensitivity as S
from src.strategies import p1_baseline, p2_netting
from src.strategies.p1_baseline import generate_schedule


class TestSensitivity(unittest.TestCase):

    def test_team_memory_matches_the_team_function(self):
        G = [0.3, -0.1, 0.25, 0.0, -0.4, 0.2, 0.1]
        team = p1_baseline.remaining_impact
        for t in range(len(G)):
            self.assertTrue(math.isclose(S.make_remaining_impact(5)(t, G), team(t, G), abs_tol=1e-15))

    def test_parameters_are_restored(self):
        before = [(m.FEE, m.ALPHA, m.remaining_impact) for m in S.MODULES]
        with S.parameters(fee=0.6, alpha=0.04, memory=0):
            self.assertEqual((p1_baseline.FEE, p2_netting.ALPHA), (0.6, 0.04))
            self.assertEqual(p2_netting.remaining_impact(3, [1.0, 1.0, 1.0]), 0.0)
        self.assertEqual(before, [(m.FEE, m.ALPHA, m.remaining_impact) for m in S.MODULES])

    def test_team_values_reproduce_the_main_run(self):
        scenarios = [generate_schedule(seed, 0.5)[1] for seed in (1, 2)]
        plain = S.day_totals(scenarios, ["P1", "P2"])
        with S.parameters(**S.TEAM):
            same = S.day_totals(scenarios, ["P1", "P2"])
        for p in plain:
            self.assertTrue(all(math.isclose(a, b) for a, b in zip(plain[p], same[p])))

    def test_double_fee_adds_exactly_the_fee_cost(self):
        scenario = generate_schedule(1, 0.5)[1]
        base = p2_netting.run_p2(scenario)[0]
        with S.parameters(fee=0.6):
            doubled = p2_netting.run_p2(scenario)[0]
        fee = sum(b["fee_dollars"] for b in base)
        diff = sum(b["total_cost_dollars"] for b in doubled) - sum(b["total_cost_dollars"] for b in base)
        self.assertTrue(math.isclose(diff, fee, rel_tol=1e-9))


if __name__ == "__main__":
    unittest.main()
