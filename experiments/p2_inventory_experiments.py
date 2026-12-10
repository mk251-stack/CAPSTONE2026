"""P2 with desk inventory: full comparison runs and a sweep over the position limit.

Two variants are added to the shared runner next to P1 and P2:

    P2_inv        position between -L and +L (the desk may be short)
    P2_inv_long   position between 0 and +L (I >= 0, no short position)

Full run (all cases, every check in Liam's runner), from the repository root:

    python -m experiments.p2_inventory_experiments --replications 1000 --sensitivity-days 1000 \
        --output results/tables/p2_inventory_comparison

Sweep over the limit L, with and without shorts, plus the unwind window K:

    python -m experiments.p2_inventory_experiments --sweep --days 1000

Metrics and figures for all four models, P2 as the baseline:

    python -m experiments.p2_analysis --input results/tables/p2_inventory_comparison \
        --policies P1 P2 P2_inv P2_inv_long --baseline P2 \
        --runner P2_inv=experiments.p2_inventory_experiments:run_p2_inv \
        --runner P2_inv_long=experiments.p2_inventory_experiments:run_p2_inv_long

The sweep writes results/tables/p2_inventory/sweep.csv and figures in
results/figures/p2_inventory/.
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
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

LIMIT, UNWIND = 10000.0, 6  # settings of the two registered variants (see the sweep)
POLICY_SETTINGS = {
    "P2_inv": dict(limit=LIMIT, allow_short=True, unwind=UNWIND),
    "P2_inv_long": dict(limit=LIMIT, allow_short=False, unwind=UNWIND),
}
LIMITS = [0, 1000, 2500, 5000, 10000, 20000, 50000]
UNWINDS = [1, 6, 12, 24]
COLORS = {"short": A.COLORS["P2_inv"], "long": A.COLORS["P2_inv_long"]}
LABELS = {"short": "P2_inv: short allowed (-L to L)", "long": "P2_inv_long: no short (0 to L)"}


def run_p2_inv(scenario, reference_price=100.0):
    return run_p2_inventory(scenario, reference_price, **POLICY_SETTINGS["P2_inv"])


def run_p2_inv_long(scenario, reference_price=100.0):
    return run_p2_inventory(scenario, reference_price, **POLICY_SETTINGS["P2_inv_long"])


def make_adapter(**settings):
    def adapter(original_orders, scenario, reference_price):
        return run_p2_inventory(scenario, reference_price, **settings)
    return adapter


def register() -> None:
    runner.POLICIES["P2"] = p2_adapter
    for name, settings in POLICY_SETTINGS.items():
        runner.POLICIES[name] = make_adapter(**settings)
        A.register_runner(name, partial(run_p2_inventory, **settings))


def day_stats(buckets) -> dict:
    inv = np.array([r["desk_inventory_end"] for r in buckets])
    ext = sum(r["external_buy_shares"] + r["external_sell_shares"] for r in buckets)
    return dict(cost=sum(r["total_cost_dollars"] for r in buckets),
                fees=sum(r["fee_dollars"] for r in buckets),
                current=sum(r["current_impact_cost_dollars"] for r in buckets),
                old=sum(r["old_impact_cost_dollars"] for r in buckets),
                external=ext, peak_inventory=float(np.abs(inv).max()),
                mean_abs_inventory=float(np.abs(inv).mean()),
                last_bucket_external=buckets[-1]["external_buy_shares"] + buckets[-1]["external_sell_shares"],
                trading_buckets=int(sum(1 for r in buckets if r["external_buy_shares"] + r["external_sell_shares"] > 0)))


def sweep(days: int = 1000) -> pd.DataFrame:
    scenarios = [generate_schedule(seed, 0.5)[1] for seed in range(1, days + 1)]
    p1 = np.array([sum(r["total_cost_dollars"] for r in run_p1(s)[0]) for s in scenarios])
    p2 = np.array([sum(r["total_cost_dollars"] for r in run_p2(s)[0]) for s in scenarios])
    settings = [(L, short, UNWIND) for short in (True, False) for L in LIMITS]
    settings += [(LIMIT, short, K) for short in (True, False) for K in UNWINDS if K != UNWIND]
    rows = []
    for L, short, K in settings:
        stats = pd.DataFrame([day_stats(run_p2_inventory(s, limit=L, allow_short=short, unwind=K)[0])
                              for s in scenarios])
        vs_p2 = p2 - stats.cost.values
        m, lo, hi = A.ci(vs_p2)
        rows.append(dict(limit=L, shorts="short" if short else "long", unwind=K, days=days,
                         cost=stats.cost.mean(), fees=stats.fees.mean(), current_impact=stats.current.mean(),
                         old_impact=stats.old.mean(), external_shares=stats.external.mean(),
                         trading_buckets=stats.trading_buckets.mean(),
                         peak_inventory=stats.peak_inventory.mean(), mean_abs_inventory=stats.mean_abs_inventory.mean(),
                         last_bucket_external=stats.last_bucket_external.mean(),
                         savings_vs_p2=m, savings_vs_p2_ci_low=lo, savings_vs_p2_ci_high=hi,
                         savings_vs_p2_pct=100 * m / p2.mean(), days_cheaper_than_p2_pct=100 * (vs_p2 > 1e-9).mean(),
                         savings_vs_p1_pct=100 * (p1.mean() - stats.cost.mean()) / p1.mean(),
                         p1_cost=p1.mean(), p2_cost=p2.mean()))
    return pd.DataFrame(rows)


def fig_limit(sw: pd.DataFrame, out: Path) -> None:
    d = sw[sw.unwind == UNWIND]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    xs = np.arange(len(LIMITS))
    for key in ("short", "long"):
        s = d[d.shorts == key].set_index("limit").loc[LIMITS]
        ax.plot(xs, s.cost, color=COLORS[key], lw=2, marker="o", ms=5, label=LABELS[key])
    p1, p2 = d.p1_cost.iloc[0], d.p2_cost.iloc[0]
    for y, name, c in ((p1, "P1", A.COLORS["P1"]), (p2, "P2 (L = 0)", A.COLORS["P2"])):
        ax.axhline(y, color=c, lw=1, ls="--")
        ax.text(-0.3, y, f"{name} ${y:,.0f}", va="bottom", fontsize=8, color=A.INK)
    ax.set_xticks(xs, [f"{L:,}" for L in LIMITS])
    ax.set_xlim(-0.4, len(LIMITS) - 0.6)
    ax.legend(loc="lower left")
    ax.set_ylim(0, p1 * 1.08)
    ax.set_xlabel("Position limit L (shares)")
    ax.set_ylabel("Mean cost per day ($)")
    ax.set_title("Daily cost of P2 with desk inventory, by position limit")
    fig.text(0.01, 0.01, f"Baseline case, {int(d.days.iloc[0]):,} days; band shrinks to 0 over the last "
             f"{UNWIND} buckets.", fontsize=8, color=A.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "1_cost_by_limit.png")
    plt.close(fig)


def fig_paths(out: Path, seed: int = 1) -> None:
    """Desk position and exchange trades through one day, both variants at the registered limit."""
    scenario = generate_schedule(seed, 0.5)[1]
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    x = np.arange(1, T + 1)
    for key, short in (("short", True), ("long", False)):
        b = run_p2_inventory(scenario, limit=LIMIT, allow_short=short, unwind=UNWIND)[0]
        axes[0].plot(x, [r["desk_inventory_end"] for r in b], color=COLORS[key], lw=2, label=LABELS[key])
        axes[1].plot(x, np.cumsum([r["external_buy_shares"] + r["external_sell_shares"] for r in b]),
                     color=COLORS[key], lw=2)
    p2 = run_p2(scenario)[0]
    axes[1].plot(x, np.cumsum([r["external_buy_shares"] + r["external_sell_shares"] for r in p2]),
                 color=A.COLORS["P2"], lw=2, label="P2 (no inventory)")
    for ax in axes:
        ax.axhline(0, color=A.INK, lw=0.8)
    axes[0].axhline(LIMIT, color=A.INK2, lw=0.8, ls=":")
    axes[0].axhline(-LIMIT, color=A.INK2, lw=0.8, ls=":")
    axes[0].set_ylabel("Desk position (shares)")
    axes[0].set_title(f"One day (seed {seed}): desk position and exchange volume, L = {LIMIT:,.0f}")
    axes[0].set_ylim(-LIMIT * 1.15, LIMIT * 1.6)
    axes[0].legend(loc="upper center", ncol=2, fontsize=8)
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
        cols = ["limit", "shorts", "unwind", "cost", "savings_vs_p2", "savings_vs_p2_pct", "days_cheaper_than_p2_pct",
                "savings_vs_p1_pct", "external_shares", "old_impact", "peak_inventory", "last_bucket_external"]
        print(sw[cols].to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
        return
    register()
    runner.main()


if __name__ == "__main__":
    main()
