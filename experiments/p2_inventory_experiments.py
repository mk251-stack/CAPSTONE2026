"""P2 with desk inventory (long only): full runs and a sweep over the position limit.

``P2_inv`` is added to the shared runner next to P1 and P2: the desk may carry a
long position of up to L shares between buckets and is never short (I >= 0)
(``src/strategies/p2_inventory.py``). Holding inventory costs nothing, as in the
course model, so all of Liam's runner checks apply unchanged.

Full run (all cases, every check in Liam's runner), from the repository root:

    python -m experiments.p2_inventory_experiments --replications 1000 --sensitivity-days 1000 \
        --output results/tables/p2_inventory_comparison

Metrics and figures for the three models, P2 as the baseline:

    python -m experiments.p2_analysis --input results/tables/p2_inventory_comparison \
        --policies P1 P2 P2_inv --baseline P2 \
        --runner P2_inv=experiments.p2_inventory_experiments:run_p2_inv

Sweep over the limit L:

    python -m experiments.p2_inventory_experiments --sweep --days 1000

The sweep writes results/tables/p2_inventory/sweep.csv and figures in
results/figures/p2_inventory/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments import p1_experiments as runner  # noqa: E402
from experiments import p2_analysis as A  # noqa: E402
from experiments.p2_experiments import p2_adapter  # noqa: E402
from src.strategies.p1_baseline import T, generate_schedule, run_p1  # noqa: E402
from src.strategies.p2_inventory import run_p2_inventory  # noqa: E402
from src.strategies.p2_netting import run_p2  # noqa: E402

LIMIT, UNWIND = 10000.0, 6  # settings of P2_inv (see the sweep)
SETTINGS = dict(limit=LIMIT, unwind=UNWIND)
LIMITS = [0, 1000, 2500, 5000, 10000, 20000, 50000]


def run_p2_inv(scenario, reference_price=100.0):
    return run_p2_inventory(scenario, reference_price, **SETTINGS)


def p2_inv_adapter(original_orders, scenario, reference_price):
    return run_p2_inv(scenario, reference_price)


def register() -> None:
    runner.POLICIES["P2"] = p2_adapter
    runner.POLICIES["P2_inv"] = p2_inv_adapter
    A.register_runner("P2_inv", run_p2_inv)


def day_stats(buckets) -> dict:
    inv = np.array([r["desk_inventory_end"] for r in buckets])
    return dict(cost=sum(r["total_cost_dollars"] for r in buckets),
                fees=sum(r["fee_dollars"] for r in buckets),
                current=sum(r["current_impact_cost_dollars"] for r in buckets),
                old=sum(r["old_impact_cost_dollars"] for r in buckets),
                external=sum(r["external_buy_shares"] + r["external_sell_shares"] for r in buckets),
                peak_inventory=float(inv.max()), mean_inventory=float(inv.mean()),
                last_bucket_external=buckets[-1]["external_buy_shares"] + buckets[-1]["external_sell_shares"])


def sweep(days: int = 1000) -> pd.DataFrame:
    scenarios = [generate_schedule(seed, 0.5)[1] for seed in range(1, days + 1)]
    p1 = np.array([sum(r["total_cost_dollars"] for r in run_p1(s)[0]) for s in scenarios])
    p2 = np.array([sum(r["total_cost_dollars"] for r in run_p2(s)[0]) for s in scenarios])
    rows = []
    for L in LIMITS:
        stats = pd.DataFrame([day_stats(run_p2_inventory(s, limit=L, unwind=UNWIND)[0]) for s in scenarios])
        vs_p2 = p2 - stats.cost.values
        m, lo, hi = A.ci(vs_p2)
        rows.append(dict(limit=L, unwind=UNWIND, days=days,
                         cost=stats.cost.mean(), fees=stats.fees.mean(), current_impact=stats.current.mean(),
                         old_impact=stats.old.mean(), external_shares=stats.external.mean(),
                         peak_inventory=stats.peak_inventory.mean(), mean_inventory=stats.mean_inventory.mean(),
                         last_bucket_external=stats.last_bucket_external.mean(),
                         savings_vs_p2=m, savings_vs_p2_ci_low=lo, savings_vs_p2_ci_high=hi,
                         savings_vs_p2_pct=100 * m / p2.mean(),
                         days_cheaper_than_p2_pct=100 * (vs_p2 > 1e-9).mean(),
                         savings_vs_p1_pct=100 * (p1.mean() - stats.cost.mean()) / p1.mean(),
                         p1_cost=p1.mean(), p2_cost=p2.mean()))
    return pd.DataFrame(rows)


def fig_limit(sw: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    xs = np.arange(len(LIMITS))
    s = sw.set_index("limit").loc[LIMITS]
    ax.errorbar(xs, s.cost, yerr=[s.savings_vs_p2_ci_high - s.savings_vs_p2, s.savings_vs_p2 - s.savings_vs_p2_ci_low],
                color=A.COLORS["P2_inv"], lw=2, marker="o", ms=5, ecolor=A.INK2, capsize=3, label="P2_inv")
    for x, (_, r) in zip(xs, s.iterrows()):
        if r.name:
            ax.text(x, r.cost - 170, f"{r.savings_vs_p2_pct:.0f}%", ha="center", va="top", fontsize=8, color=A.INK)
    best = s.cost.idxmin()
    ax.plot(LIMITS.index(best), s.cost.min(), marker="o", ms=10, mfc="none", mec=A.INK, mew=1.2)
    p1, p2 = sw.p1_cost.iloc[0], sw.p2_cost.iloc[0]
    for y, name, c in ((p1, "P1", A.COLORS["P1"]), (p2, "P2 (no inventory)", A.COLORS["P2"])):
        ax.axhline(y, color=c, lw=1, ls="--")
        ax.text(len(LIMITS) - 0.65, y, f"{name} ${y:,.0f}", va="bottom", ha="right", fontsize=8, color=A.INK)
    ax.set_xticks(xs, [f"{L:,}" for L in LIMITS])
    ax.set_xlim(-0.4, len(LIMITS) - 0.6)
    ax.set_ylim(0, p1 * 1.1)
    ax.set_xlabel("Position limit L (shares), no short position")
    ax.set_ylabel("Mean cost per day ($)")
    ax.set_title("Daily cost of P2 with desk inventory, by position limit")
    fig.text(0.01, 0.01, f"Baseline case, {int(sw.days.iloc[0]):,} days. Labels: saving vs P2; circle: cheapest "
             f"limit. Limit shrinks to 0 over the last {UNWIND} buckets.", fontsize=8, color=A.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "1_cost_by_limit.png")
    plt.close(fig)


def fig_paths(out: Path, seed: int = 1) -> None:
    """Desk position and exchange volume through one day at the P2_inv settings."""
    scenario = generate_schedule(seed, 0.5)[1]
    b = run_p2_inv(scenario)[0]
    p2 = run_p2(scenario)[0]
    x = np.arange(1, T + 1)
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
    axes[0].fill_between(x, 0, [r["desk_inventory_end"] for r in b], color=A.COLORS["P2_inv"], alpha=0.35, lw=0)
    axes[0].plot(x, [r["desk_inventory_end"] for r in b], color=A.COLORS["P2_inv"], lw=2, label="Desk position")
    axes[0].plot(x, [r["position_limit"] for r in b], color=A.INK2, lw=1, ls=":", label="Limit L (shrinks at close)")
    axes[0].set_ylim(0, LIMIT * 1.35)
    axes[0].legend(loc="upper left", ncol=2, fontsize=8)
    axes[0].set_ylabel("Shares held")
    axes[0].set_title(f"One day (seed {seed}): P2_inv position and exchange volume, L = {LIMIT:,.0f}")
    axes[1].plot(x, np.cumsum([r["external_buy_shares"] + r["external_sell_shares"] for r in p2]),
                 color=A.COLORS["P2"], lw=2, label="P2")
    axes[1].plot(x, np.cumsum([r["external_buy_shares"] + r["external_sell_shares"] for r in b]),
                 color=A.COLORS["P2_inv"], lw=2, label="P2_inv")
    axes[1].set_ylim(0, None)
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].set_ylabel("Cumulative shares\nsent to exchange")
    axes[1].set_xlabel("Five-minute bucket")
    fig.tight_layout()
    fig.savefig(out / "2_one_day_paths.png")
    plt.close(fig)


def main() -> None:
    if "--sweep" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        parser.add_argument("--sweep", action="store_true")
        parser.add_argument("--days", type=int, default=1000)
        args = parser.parse_args()
        tables, figures = Path("results/tables/p2_inventory"), Path("results/figures/p2_inventory")
        tables.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)
        sw = sweep(args.days)
        sw.to_csv(tables / "sweep.csv", index=False)
        fig_limit(sw, figures)
        fig_paths(figures)
        cols = ["limit", "cost", "savings_vs_p2", "savings_vs_p2_pct", "days_cheaper_than_p2_pct",
                "savings_vs_p1_pct", "external_shares", "mean_inventory", "last_bucket_external"]
        print(sw[cols].to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
        return
    register()
    runner.main()


if __name__ == "__main__":
    main()
