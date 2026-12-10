"""Compare P1 and P2: reliability checks, comparison metrics and figures.

Run after the comparison experiment, from the repository root:

    python -m experiments.p2_experiments --replications 1000 --sensitivity-days 1000 \
        --output results/tables/p1_p2_comparison
    python -m experiments.p2_analysis --input results/tables/p1_p2_comparison

Writes results/tables/p2_analysis/metrics.csv, robustness.csv, reliability.json
and figures to results/figures/p2_analysis/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.simulation import OrderSide  # noqa: E402
from src.strategies.p1_baseline import ALPHA, FEE, T, TYPES, generate_schedule, run_p1  # noqa: E402
from src.strategies.p2_netting import run_p2  # noqa: E402

P1_COLOR, P2_COLOR = "#257de0", "#f47230"  # categorical slots 1 and 2 of the reference palette
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CASES = [("cv_low", 0.25), ("baseline", 0.5), ("cv_high", 1.0)]
COMPONENTS = [
    ("fee_dollars", "Fees"),
    ("current_impact_cost_dollars", "Current impact"),
    ("old_impact_cost_dollars", "Old impact"),
    ("total_cost_dollars", "Total"),
]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150,
})


def ci(values) -> tuple[float, float, float]:
    """Mean and normal-approximation 95% interval."""
    v = np.asarray(values, dtype=float)
    half = 1.96 * v.std(ddof=1) / math.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half


# ---------------------------------------------------------------- robustness

def bucket_flows(scenario):
    """Scheduled buy and sell shares per bucket, each trader's pieces combined."""
    flows = []
    for orders in scenario.orders_by_interval:
        b = sum(float(o.quantity) for o in orders if o.side is OrderSide.BUY)
        s = sum(float(o.quantity) for o in orders if o.side is OrderSide.SELL)
        flows.append((b, s))
    return flows


def signed_sqrt(x):
    return math.copysign(ALPHA * math.sqrt(abs(x)), x) if x else 0.0


def day_cost(flows, net_only: bool, convention: str) -> float:
    """Daily cost in dollars under an alternative impact convention.

    net_only=False is P1 (every scheduled share trades), True is P2 (only B - S).
    convention "shared_net": every external share pays the impact of the bucket's
    net external flow; "by_side": buyers pay alpha*sqrt(total buys), sellers pay
    alpha*sqrt(total sells), memory alpha*(sqrt(B) - sqrt(S)).
    """
    G, total = [], 0.0
    for t, (b, s) in enumerate(flows):
        if net_only:
            x = b - s
            b, s = max(x, 0.0), max(-x, 0.0)
        J = math.fsum((6 - h) / 6 * G[t - h] for h in range(1, min(5, t) + 1))
        net = b - s
        if convention == "shared_net":
            g = signed_sqrt(net)
            current = net * g
        elif convention == "by_side":
            g = ALPHA * (math.sqrt(b) - math.sqrt(s))
            current = ALPHA * (b * math.sqrt(b) + s * math.sqrt(s))
        else:
            raise ValueError(convention)
        total += ((b + s) * FEE + current + net * J) / 100
        G.append(g)
    return total


def robustness(days: int, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = daily[(daily.case == "baseline") & (daily.seed <= days)]
    wide = base.pivot_table(index="seed", columns="policy", values="total_cost_dollars")
    m, lo, hi = ci(wide.P1 - wide.P2)
    rows.append(dict(convention="Team convention (current)", p1=wide.P1.mean(), p2=wide.P2.mean(),
                     savings=m, ci_low=lo, ci_high=hi, days_saving=float((wide.P1 > wide.P2).mean())))
    labels = {"by_side": "Impact by side (buys and sells separately)",
              "shared_net": "Impact of net flow (all models alike)"}
    for conv, label in labels.items():
        p1, p2 = [], []
        for seed in range(1, days + 1):
            flows = bucket_flows(generate_schedule(seed, 0.5)[1])
            p1.append(day_cost(flows, False, conv))
            p2.append(day_cost(flows, True, conv))
        p1, p2 = np.array(p1), np.array(p2)
        m, lo, hi = ci(p1 - p2)
        rows.append(dict(convention=label, p1=p1.mean(), p2=p2.mean(), savings=m,
                         ci_low=lo, ci_high=hi, days_saving=float((p1 > p2).mean())))
    return pd.DataFrame(rows)


def intraday(days: int) -> pd.DataFrame:
    """Mean external shares and cost per bucket, baseline case."""
    acc = {k: np.zeros(T) for k in ("p1_ext", "p2_ext", "p1_cost", "p2_cost")}
    for seed in range(1, days + 1):
        _, scenario = generate_schedule(seed, 0.5)
        b1, _ = run_p1(scenario)
        b2, _ = run_p2(scenario)
        acc["p1_ext"] += [r["external_buy_shares"] + r["external_sell_shares"] for r in b1]
        acc["p2_ext"] += [r["external_buy_shares"] + r["external_sell_shares"] for r in b2]
        acc["p1_cost"] += [r["total_cost_dollars"] for r in b1]
        acc["p2_cost"] += [r["total_cost_dollars"] for r in b2]
    out = pd.DataFrame({k: v / days for k, v in acc.items()})
    out.insert(0, "bucket", np.arange(1, T + 1))
    return out


# ---------------------------------------------------------------- figures

def fig_components(daily, out):
    base = daily[daily.case == "baseline"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(COMPONENTS))
    for i, (pol, color) in enumerate((("P1", P1_COLOR), ("P2", P2_COLOR))):
        d = base[base.policy == pol]
        stats = [ci(d[c]) for c, _ in COMPONENTS]
        means = [s[0] for s in stats]
        err = [[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]
        ax.bar(x + (i - 0.5) * 0.36, means, 0.34, color=color, label=pol, yerr=err,
               error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for xi, mv in zip(x + (i - 0.5) * 0.36, means):
            ax.text(xi, mv + 60, f"${mv:,.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [label for _, label in COMPONENTS])
    ax.set_ylabel("Mean cost per day ($)")
    ax.set_title("Mean daily cost by component, baseline case (1,000 days)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, base.groupby("policy").total_cost_dollars.mean().max() * 1.15)
    fig.text(0.01, 0.01, "Error bars: 95% CI of the mean.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "1_cost_components.png")
    plt.close(fig)


def fig_savings_hist(paired, out):
    s = paired[paired.case == "baseline"].savings_dollars
    m, lo, hi = ci(s)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(s, bins=40, color=P2_COLOR, edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(m, color=INK2, lw=1, ls="--")
    top = ax.get_ylim()[1]
    ax.text(0.02, 0.95, f"Mean ${m:,.0f} (95% CI {lo:,.0f} to {hi:,.0f}), dashed line\n"
            f"P2 cheaper on {100 * (s > 0).mean():.1f}% of days (right of 0)",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_ylim(0, top * 1.25)
    ax.set_xlabel("Savings per day, P1 cost minus P2 cost ($)")
    ax.set_ylabel("Days")
    ax.set_title("Distribution of paired daily savings, baseline case")
    fig.tight_layout()
    fig.savefig(out / "2_savings_distribution.png")
    plt.close(fig)


def fig_savings_by_case(paired, daily, out):
    rows = []
    for case, cv in CASES:
        s = paired[paired.case == case].savings_dollars
        p1 = daily[(daily.case == case) & (daily.policy == "P1")].total_cost_dollars.mean()
        m, lo, hi = ci(s)
        rows.append((cv, m, lo, hi, 100 * m / p1))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for i, (cv, m, lo, hi, pct) in enumerate(rows):
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=P2_COLOR, ms=8,
                    ecolor=INK2, capsize=4)
        ax.text(i + 0.08, m, f"${m:,.0f}  ({pct:.0f}% of P1)", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(rows)), [f"CV {cv}" for cv, *_ in rows])
    ax.set_xlim(-0.4, len(rows) - 0.2)
    ax.set_ylim(0, max(r[3] for r in rows) * 1.2)
    ax.set_ylabel("Mean savings per day ($)")
    ax.set_title("Paired savings of P2 over P1 by order-size variability")
    fig.text(0.01, 0.01, "Points: mean of 1,000 paired days; bars: 95% CI.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "3_savings_by_case.png")
    plt.close(fig)


def fig_netting_scatter(daily, out):
    base = daily[daily.case == "baseline"]
    w = base.pivot_table(index="seed", columns="policy", values=["total_cost_dollars", "netting_rate"])
    sav = w["total_cost_dollars"]["P1"] - w["total_cost_dollars"]["P2"]
    rate = 100 * w["netting_rate"]["P2"]
    r = np.corrcoef(rate, sav)[0, 1]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.scatter(rate, sav, s=10, color=P2_COLOR, alpha=0.55, linewidths=0)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Share of scheduled shares netted internally (%)")
    ax.set_ylabel("Savings per day ($)")
    ax.set_title("Daily savings against netting rate, baseline case")
    ax.text(0.02, 0.95, f"Correlation r = {r:.2f}; each dot is one day", transform=ax.transAxes,
            va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "4_savings_vs_netting.png")
    plt.close(fig)


def fig_types(types, out):
    base = types[types.case == "baseline"]
    order = [t[0] for t in TYPES]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(order))
    for i, (pol, color) in enumerate((("P1", P1_COLOR), ("P2", P2_COLOR))):
        d = base[base.policy == pol]
        cents = [100 * d[d.trader_type == k].cost_dollars.sum() / d[d.trader_type == k].scheduled_shares.sum()
                 for k in order]
        ax.bar(x + (i - 0.5) * 0.36, cents, 0.34, color=color, label=pol)
    ax.set_xticks(x, order)
    ax.set_ylabel("Cost per requested share (cents)")
    ax.set_title("Cost per share by trader type, baseline case")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.01, "P2 allocation is provisional: desk cost goes to the excess side in each bucket.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "5_cost_per_share_by_type.png")
    plt.close(fig)


def fig_intraday(day_profile, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(day_profile.bucket, day_profile.p1_ext, color=P1_COLOR, lw=2)
    ax.plot(day_profile.bucket, day_profile.p2_ext, color=P2_COLOR, lw=2)
    ax.text(79, day_profile.p1_ext.iloc[-1], " P1", color=INK, va="center", fontsize=9)
    ax.text(79, day_profile.p2_ext.iloc[-1], " P2", color=INK, va="center", fontsize=9)
    ax.set_xlim(1, 84)
    ax.set_ylim(0, None)
    ax.set_xlabel("Five-minute bucket")
    ax.set_ylabel("Mean shares sent to exchange")
    ax.set_title("Shares sent to the exchange through the day")
    fig.text(0.01, 0.01, f"Mean over seeds 1-{int(day_profile.attrs.get('days', 0))}, baseline case.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "6_intraday_external_shares.png")
    plt.close(fig)


def fig_robustness(rob, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    y = np.arange(len(rob))[::-1]
    ax.barh(y, rob.savings, 0.5, color=P2_COLOR,
            xerr=[rob.savings - rob.ci_low, rob.ci_high - rob.savings], error_kw=dict(ecolor=INK2, capsize=3))
    for yi, (_, r) in zip(y, rob.iterrows()):
        ax.text(r.ci_high + 120, yi, f"${r.savings:,.0f} ({100 * r.savings / r.p1:.0f}% of P1)",
                va="center", fontsize=8, color=INK)
    ax.set_yticks(y, rob.convention)
    ax.set_xlim(0, rob.ci_high.max() * 1.45)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean savings per day, P1 minus P2 ($)")
    ax.set_title("Savings under three impact conventions, baseline case")
    fig.tight_layout()
    fig.savefig(out / "7_robustness_conventions.png")
    plt.close(fig)


# ---------------------------------------------------------------- tables

def metric_table(daily, paired, types) -> pd.DataFrame:
    rows = []
    for case, cv in CASES:
        d = daily[daily.case == case]
        s = paired[paired.case == case].savings_dollars
        p1 = d[d.policy == "P1"]
        p2 = d[d.policy == "P2"]
        m, lo, hi = ci(s)
        t = types[types.case == case]
        worse = []
        for k, *_ in TYPES:
            c = {pol: t[(t.policy == pol) & (t.trader_type == k)].cost_dollars.sum() for pol in ("P1", "P2")}
            if c["P2"] > c["P1"]:
                worse.append(k)
        rows.append({
            "case": case, "cv": cv, "days": len(s),
            "p1_cost_per_day": p1.total_cost_dollars.mean(),
            "p2_cost_per_day": p2.total_cost_dollars.mean(),
            "savings_per_day": m, "savings_ci_low": lo, "savings_ci_high": hi,
            "savings_pct_of_p1": 100 * m / p1.total_cost_dollars.mean(),
            "days_p2_cheaper_pct": 100 * (s > 0).mean(),
            "worst_day_savings": s.min(),
            "p1_cost_bps": p1.cost_basis_points.mean(), "p2_cost_bps": p2.cost_basis_points.mean(),
            "p2_netting_rate_pct": 100 * p2.netting_rate.mean(),
            "external_shares_reduction_pct": 100 * (1 - p2.external_shares.mean() / p1.external_shares.mean()),
            "p1_cost_sd": p1.total_cost_dollars.std(), "p2_cost_sd": p2.total_cost_dollars.std(),
            "trader_types_worse_off": ",".join(worse) or "none",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/tables/p1_p2_comparison")
    parser.add_argument("--robustness-days", type=int, default=1000)
    parser.add_argument("--intraday-days", type=int, default=200)
    args = parser.parse_args()

    src = Path(args.input)
    daily = pd.read_csv(src / "daily_results.csv")
    paired = pd.read_csv(src / "paired_savings.csv")
    types = pd.read_csv(src / "type_daily_results.csv")
    checks = pd.read_csv(src / "accounting_checks.csv")

    tables = Path("results/tables/p2_analysis")
    figures = Path("results/figures/p2_analysis")
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    reliability = {
        "day_runs": int(len(daily)),
        "failed_runs": int((daily.status != "ok").sum()),
        "quantity_checks_passed": int((checks.quantity_check == "passed").sum()),
        "quantity_checks_total": int(len(checks)),
        "baseline_savings_standard_error": float(
            paired[paired.case == "baseline"].savings_dollars.std(ddof=1)
            / math.sqrt((paired.case == "baseline").sum())),
    }
    metrics = metric_table(daily, paired, types)
    rob = robustness(args.robustness_days, daily)
    profile = intraday(args.intraday_days)
    profile.attrs["days"] = args.intraday_days

    metrics.to_csv(tables / "metrics.csv", index=False)
    rob.to_csv(tables / "robustness.csv", index=False)
    profile.to_csv(tables / "intraday_profile.csv", index=False)
    (tables / "reliability.json").write_text(json.dumps(reliability, indent=2))

    fig_components(daily, figures)
    fig_savings_hist(paired, figures)
    fig_savings_by_case(paired, daily, figures)
    fig_netting_scatter(daily, figures)
    fig_types(types, figures)
    fig_intraday(profile, figures)
    fig_robustness(rob, figures)

    pd.set_option("display.width", 200)
    print(json.dumps(reliability, indent=2))
    print(metrics.T.to_string())
    print(rob.to_string(index=False))
    print(f"Figures: {figures}")


if __name__ == "__main__":
    main()
