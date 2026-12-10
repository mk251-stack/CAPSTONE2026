"""Run P1 and P2 together on identical days, using the shared P1 runner.

Run from the repository root:
python -m experiments.p2_experiments --replications 1000 --sensitivity-days 1000 --output results/tables/p1_p2_comparison

This registers P2 with ``experiments.p1_experiments`` without editing that file,
then runs it. Every option of the P1 runner is accepted unchanged.
"""

from experiments import p1_experiments as runner
from src.strategies.p2_netting import run_p2


def p2_adapter(original_orders, scenario, reference_price):
    """P2 schedule netting on the same scheduled pieces as P1."""
    return run_p2(scenario, reference_price)


runner.POLICIES["P2"] = p2_adapter


if __name__ == "__main__":
    runner.main()
