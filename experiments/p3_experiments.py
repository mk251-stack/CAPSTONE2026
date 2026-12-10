"""Run P1, P2 and P3 together on identical days, using the shared P1 runner.

Run from the repository root:
python -m experiments.p3_experiments --replications 1000 --sensitivity-days 1000 --output results/tables/p1_p2_p3_comparison

This registers P2 and P3 with ``experiments.p1_experiments`` without editing
that file, then runs it. Every option of the P1 runner is accepted unchanged.
P3 re-solves an optimization every interval (about 1-2 s per day), so a full
run takes far longer than P1 and P2; use fewer replications for a quick check.
"""

from experiments import p1_experiments as runner
from experiments.p2_experiments import p2_adapter
from src.strategies.p3_optimization import run_p3


def p3_adapter(original_orders, scenario, reference_price):
    """P3 rolling-horizon optimization on the same day as P1 and P2.

    P3 rebuilds each original order (arrival, deadline, quantity) from the
    scheduled pieces and reveals it only when it arrives.
    """
    return run_p3(scenario, reference_price)


runner.POLICIES["P2"] = p2_adapter
runner.POLICIES["P3"] = p3_adapter


if __name__ == "__main__":
    runner.main()
