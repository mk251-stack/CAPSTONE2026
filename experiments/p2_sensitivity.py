"""Sensitivity of the P1/P2 comparison to the cost parameters.

Changes one parameter at a time from the team values and re-runs every policy on
the same days (baseline case, CV 0.5):

- fee f: 0.15, 0.3 (team), 0.6 cents/share
- impact coefficient alpha: 0.01, 0.02 (team), 0.04 cents/sqrt(share)
- impact memory L: 0 (no memory), 2, 5 (team), 10 buckets; lag weights (L+1-h)/(L+1)

Run from the repository root:

    python -m experiments.p2_sensitivity --days 1000

Writes results/tables/p2_analysis/sensitivity.csv and
results/figures/p2_analysis/11_sensitivity.png.

Policies come from experiments.p2_analysis.RUNNERS. A P3 runner registered there
(``--runner P3=module:function``) is included only if it reads FEE, ALPHA and
remaining_impact from src.strategies.p1_baseline at call time; otherwise it would
silently keep the team values, so check before trusting its rows.
"""

from __future__ import annotations

import argparse
import importlib
import math
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments import p2_analysis as A  # noqa: E402
from src.strategies import p1_baseline, p2_netting  # noqa: E402

TEAM = dict(fee=p1_baseline.FEE, alpha=p1_baseline.ALPHA, memory=5)
GRID = [
    ("fee", "Fee f (cents/share)", [0.15, 0.3, 0.6]),
    ("alpha", "Impact coefficient alpha", [0.01, 0.02, 0.04]),
    ("memory", "Impact memory (buckets)", [0, 2, 5, 10]),
]
MODULES = (p1_baseline, p2_netting)


def make_remaining_impact(memory: int):
    """Old impact with linearly decaying weights over ``memory`` earlier buckets."""
    def remaining_impact(t, G):
        return math.fsum((memory + 1 - h) / (memory + 1) * G[t - h] for h in range(1, min(memory, t) + 1))
    return remaining_impact


@contextmanager
def parameters(fee=None, alpha=None, memory=None):
    """Temporarily set the cost parameters used by P1 and P2; always restored."""
    saved = [(m, m.FEE, m.ALPHA, m.remaining_impact) for m in MODULES]
    try:
        for m in MODULES:
            if fee is not None:
                m.FEE = fee
            if alpha is not None:
                m.ALPHA = alpha
            if memory is not None:
                m.remaining_impact = make_remaining_impact(memory)
        yield
    finally:
        for m, f, a, r in saved:
            m.FEE, m.ALPHA, m.remaining_impact = f, a, r


def day_totals(scenarios, policies) -> dict[str, np.ndarray]:
    out = {}
    for p in policies:
        out[p] = np.array([sum(b["total_cost_dollars"] for b in A.RUNNERS[p](s)[0]) for s in scenarios])
    return out


def sensitivity(days: int = 1000, policies=("P1", "P2"), baseline="P1") -> pd.DataFrame:
    scenarios = [p1_baseline.generate_schedule(seed, 0.5)[1] for seed in range(1, days + 1)]
    rows = []
    for param, label, values in GRID:
        for v in values:
            with parameters(**{param: v}):
                costs = day_totals(scenarios, policies)
            for p in policies:
                row = dict(parameter=param, label=label, value=v, team_value=(v == TEAM[param]),
                           policy=p, days=days, cost_per_day=costs[p].mean())
                if p != baseline:
                    s = costs[baseline] - costs[p]
                    m, lo, hi = A.ci(s)
                    row.update(savings=m, ci_low=lo, ci_high=hi,
                               savings_pct=100 * m / costs[baseline].mean(),
                               days_cheaper_pct=100 * (s > 0).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def fig_sensitivity(sens: pd.DataFrame, out: Path, baseline="P1") -> None:
    others = [p for p in sens.policy.unique() if p != baseline]
    fig, axes = plt.subplots(1, len(GRID), figsize=(9.6, 3.4), sharey=True)
    top = sens.ci_high.max()
    for ax, (param, label, values) in zip(axes, GRID):
        offs, _ = A._offsets(len(others), 0.4)
        for off, p in zip(offs, others):
            d = sens[(sens.parameter == param) & (sens.policy == p)].set_index("value").loc[values]
            x = np.arange(len(values)) + off
            ax.errorbar(x, d.savings, yerr=[d.savings - d.ci_low, d.ci_high - d.savings], fmt="o",
                        color=A.color(p, others), ecolor=A.INK2, capsize=3, ms=6,
                        label=p if param == "fee" else None)
            for xi, (_, r) in zip(x, d.iterrows()):
                ax.text(xi + 0.08, r.savings, f"{r.savings_pct:.0f}%", va="center", fontsize=7, color=A.INK)
        ticks = [f"{v:g}*" if v == TEAM[param] else f"{v:g}" for v in values]
        ax.set_xticks(range(len(values)), ticks)
        ax.set_xlim(-0.5, len(values) - 0.3)
        ax.set_xlabel(label)
        ax.axhline(0, color=A.INK, lw=0.8)
    axes[0].set_ylabel(f"Mean savings over {baseline} per day ($)")
    axes[0].set_ylim(min(0, sens.ci_low.min() * 1.1), top * 1.15)
    if len(others) > 1:
        axes[0].legend(loc="upper left")
    fig.suptitle("Savings when one cost parameter changes, baseline case", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.text(0.01, 0.01, f"* team value. Bars: 95% CI over {int(sens.days.iloc[0]):,} paired days; "
             f"labels: % of {baseline} cost.", fontsize=8, color=A.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "11_sensitivity.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=1000)
    parser.add_argument("--policies", nargs="+", default=["P1", "P2"])
    parser.add_argument("--baseline", default="P1")
    parser.add_argument("--runner", action="append", default=[], help="NAME=module:function")
    args = parser.parse_args()
    for spec in args.runner:
        name, target = spec.split("=", 1)
        module, fn = target.split(":", 1)
        A.register_runner(name, getattr(importlib.import_module(module), fn))

    tables, figures = Path("results/tables/p2_analysis"), Path("results/figures/p2_analysis")
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    sens = sensitivity(args.days, args.policies, args.baseline)
    sens.to_csv(tables / "sensitivity.csv", index=False)
    fig_sensitivity(sens, figures, args.baseline)
    cols = ["parameter", "value", "policy", "cost_per_day", "savings", "ci_low", "ci_high", "savings_pct",
            "days_cheaper_pct"]
    print(sens[cols].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    main()
