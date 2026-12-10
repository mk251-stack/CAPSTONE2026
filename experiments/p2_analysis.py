"""Compare any set of policies (P1, P2, later P3): reliability, metrics and figures.

Run after the comparison experiment, from the repository root:

    python -m experiments.p2_experiments --replications 1000 --sensitivity-days 1000 \
        --output results/tables/p1_p2_comparison
    python -m experiments.p2_analysis --input results/tables/p1_p2_comparison

Choosing models and the baseline for paired savings:

    python -m experiments.p2_analysis --policies P1 P2 P3 --baseline P2

Paired savings are always ``baseline - other`` on the same day, so positive
means the other policy is cheaper. Figures that need bucket-level results
(intraday profile, desk inventory, fill delay, solve time) re-run each policy;
register a policy that is not built in with ``--runner NAME=module:function``,
where the function takes ``scenario`` and returns ``buckets, trades`` like P1/P2.

P3-specific figures are drawn only when the policy's buckets carry the fields
listed in docs/P2_NETTING.md: ``desk_inventory_end``, ``solve_seconds`` and, in
trades, ``original_order_id`` with ``arrival_bucket``.

Outputs: results/tables/p2_analysis/*.csv and results/figures/p2_analysis/*.png.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.simulation import OrderSide  # noqa: E402
from src.strategies.p1_baseline import ALPHA, FEE, T, TYPES, generate_schedule, run_p1  # noqa: E402
from src.strategies.p2_netting import run_p2  # noqa: E402

# Fixed colour per model (reference categorical palette, slots 1-5): a model keeps its
# colour whatever else is plotted.
COLORS = {"P1": "#257de0", "P2": "#f47230", "P3": "#00b894", "P2_inv": "#f2a600", "P4": "#ee7fac",
          "P5": "#6a4ce2"}
FALLBACK = ["#6a4ce2", "#008a17", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CASES = [("cv_low", 0.25), ("baseline", 0.5), ("cv_high", 1.0)]
COMPONENTS = [
    ("fee_dollars", "Fees"),
    ("current_impact_cost_dollars", "Current impact"),
    ("old_impact_cost_dollars", "Old impact"),
    ("total_cost_dollars", "Total"),
]

# Built-in bucket-level runners: scenario -> (buckets, trades).
RUNNERS: dict[str, Callable] = {"P1": run_p1, "P2": run_p2}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150,
})


def register_runner(name: str, fn: Callable) -> None:
    """Make a policy available to the bucket-level analyses."""
    RUNNERS[name] = fn


def color(policy: str, order: Sequence[str] = ()) -> str:
    if policy in COLORS:
        return COLORS[policy]
    extra = [p for p in order if p not in COLORS]
    return FALLBACK[extra.index(policy) % len(FALLBACK)] if policy in extra else FALLBACK[0]


def ci(values) -> tuple[float, float, float]:
    """Mean and normal-approximation 95% interval."""
    v = np.asarray(values, dtype=float)
    half = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return v.mean(), v.mean() - half, v.mean() + half


def available_policies(daily: pd.DataFrame) -> list[str]:
    return sorted(daily.policy.unique())


def paired(daily: pd.DataFrame, baseline: str, other: str, case: str | None = None) -> pd.Series:
    """Daily savings baseline - other on matched (case, seed), ok runs only."""
    d = daily[daily.status == "ok"] if "status" in daily else daily
    if case is not None:
        d = d[d.case == case]
    wide = d.pivot_table(index=["case", "seed"], columns="policy", values="total_cost_dollars")
    if baseline not in wide or other not in wide:
        return pd.Series(dtype=float, name=f"{baseline}-{other}")
    wide = wide[[baseline, other]].dropna()
    return (wide[baseline] - wide[other]).rename(f"{baseline}-{other}")


# ---------------------------------------------------------------- robustness (P1 and P2 only)

def bucket_flows(scenario):
    """Scheduled buy and sell shares per bucket."""
    flows = []
    for orders in scenario.orders_by_interval:
        b = sum(float(o.quantity) for o in orders if o.side is OrderSide.BUY)
        s = sum(float(o.quantity) for o in orders if o.side is OrderSide.SELL)
        flows.append((b, s))
    return flows


def signed_sqrt(x):
    return math.copysign(ALPHA * math.sqrt(abs(x)), x) if x else 0.0


def day_cost(flows, net_only: bool, convention: str) -> float:
    """Daily P1 (net_only=False) or P2 (True) cost under an alternative impact convention.

    "shared_net": every external share pays the impact of the bucket's net external flow.
    "by_side": buyers pay alpha*sqrt(total buys), sellers alpha*sqrt(total sells);
    memory alpha*(sqrt(B) - sqrt(S)). P3 needs re-solving under each convention instead.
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
    """P1 - P2 savings, baseline case, under the team and two alternative conventions."""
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


# ---------------------------------------------------------------- bucket-level runs

def bucket_runs(days: int, policies: Sequence[str], cv: float = 0.5) -> dict[str, list]:
    """Re-run each policy with a runner on seeds 1..days; returns per-policy lists of (buckets, trades)."""
    runs = {p: [] for p in policies if p in RUNNERS}
    for seed in range(1, days + 1):
        _, scenario = generate_schedule(seed, cv)
        for p in runs:
            runs[p].append(RUNNERS[p](scenario))
    return runs


def intraday(days: int, policies: Sequence[str] = ("P1", "P2"), runs: dict | None = None) -> pd.DataFrame:
    """Mean external shares and cost per bucket, baseline case."""
    runs = runs or bucket_runs(days, policies)
    out = pd.DataFrame({"bucket": np.arange(1, T + 1)})
    for p, day_list in runs.items():
        ext = np.mean([[r["external_buy_shares"] + r["external_sell_shares"] for r in b] for b, _ in day_list], axis=0)
        cost = np.mean([[r["total_cost_dollars"] for r in b] for b, _ in day_list], axis=0)
        out[f"{p}_ext"] = ext
        out[f"{p}_cost"] = cost
    out.attrs["days"] = days
    return out


def desk_extras(runs: dict) -> pd.DataFrame:
    """P3-style metrics from bucket results, for any policy that reports them."""
    rows = []
    for p, day_list in runs.items():
        for day, (buckets, trades) in enumerate(day_list, start=1):
            row = {"policy": p, "seed": day}
            if buckets and "desk_inventory_end" in buckets[0]:
                inv = np.array([b["desk_inventory_end"] for b in buckets], dtype=float)
                row.update(peak_abs_inventory=float(np.abs(inv).max()),
                           inventory_share_buckets=float(np.abs(inv).sum()),
                           end_inventory=float(inv[-1]))
            if buckets and "solve_seconds" in buckets[0]:
                secs = np.array([b["solve_seconds"] for b in buckets], dtype=float)
                row.update(max_solve_seconds=float(secs.max()), mean_solve_seconds=float(secs.mean()))
            if buckets and "solver_status" in buckets[0]:
                row["failed_solves"] = int(sum(b["solver_status"] not in ("optimal", "ok") for b in buckets))
            if trades and "original_order_id" in trades[0] and "arrival_bucket" in trades[0]:
                done = {}
                for tr in trades:
                    if float(tr["quantity"]) > 0:
                        oid = tr["original_order_id"]
                        done[oid] = max(done.get(oid, 0), tr["bucket"] - tr["arrival_bucket"])
                row["mean_fill_delay_buckets"] = float(np.mean(list(done.values()))) if done else 0.0
                row["max_fill_delay_buckets"] = float(max(done.values())) if done else 0.0
            if "deadline_bucket" in (trades[0] if trades else {}):
                row["deadline_misses"] = int(sum(tr["bucket"] > tr["deadline_bucket"] for tr in trades))
            rows.append(row)
    return pd.DataFrame(rows)


def fill_delays(runs: dict) -> pd.DataFrame:
    """Completion delay per original order, for policies that report order ids and arrivals."""
    rows = []
    for p, day_list in runs.items():
        for day, (_, trades) in enumerate(day_list, start=1):
            if not trades or "original_order_id" not in trades[0] or "arrival_bucket" not in trades[0]:
                continue
            done = {}
            for tr in trades:
                key = tr["original_order_id"]
                d = tr["bucket"] - tr["arrival_bucket"]
                if key not in done or d > done[key][0]:
                    done[key] = (d, tr["trader_type"])
            rows += [dict(policy=p, seed=day, order=k, delay=v[0], trader_type=v[1]) for k, v in done.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def _offsets(n: int, width: float = 0.8):
    w = width / n
    return [(i - (n - 1) / 2) * w for i in range(n)], w * 0.95


def components(daily) -> list[tuple[str, str]]:
    """Cost components to show; holding cost only when some policy pays it."""
    if "holding_cost_dollars" in daily and daily.holding_cost_dollars.fillna(0).abs().sum() > 0:
        return COMPONENTS[:3] + [("holding_cost_dollars", "Holding")] + COMPONENTS[3:]
    return COMPONENTS


def fig_components(daily, out, policies=("P1", "P2")):
    base = daily[daily.case == "baseline"]
    comps = components(daily)
    fig, ax = plt.subplots(figsize=(6.8 + 0.8 * (len(comps) - 4), 3.6))
    x = np.arange(len(comps))
    offs, w = _offsets(len(policies))
    for off, pol in zip(offs, policies):
        d = base[base.policy == pol]
        stats = [ci(d[c].fillna(0)) for c, _ in comps]
        means = [s[0] for s in stats]
        err = [[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]
        ax.bar(x + off, means, w, color=color(pol, policies), label=pol, yerr=err,
               error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        # Value labels on every bar for two models; on the totals only beyond that.
        labelled = list(zip(x + off, means)) if len(policies) <= 2 else [(x[-1] + off, means[-1])]
        for xi, mv in labelled:
            ax.text(xi, mv + 60, f"${mv:,.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, [label for _, label in comps])
    ax.set_ylabel("Mean cost per day ($)")
    ax.set_title(f"Mean daily cost by component, baseline case ({base.seed.nunique():,} days)")
    ax.legend(loc="upper left", ncol=len(policies))
    ax.set_ylim(0, base[base.policy.isin(policies)].groupby("policy").total_cost_dollars.mean().max() * 1.18)
    fig.text(0.01, 0.01, "Error bars: 95% CI of the mean.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "1_cost_components.png")
    plt.close(fig)


def fig_savings_hist(daily, out, baseline="P1", other="P2"):
    s = paired(daily, baseline, other, "baseline")
    m, lo, hi = ci(s)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(s, bins=40, color=color(other), edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(m, color=INK2, lw=1, ls="--")
    top = ax.get_ylim()[1]
    ax.text(0.02, 0.95, f"Mean ${m:,.0f} (95% CI {lo:,.0f} to {hi:,.0f}), dashed line\n"
            f"{other} cheaper on {100 * (s > 0).mean():.1f}% of days (right of 0)",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_ylim(0, top * 1.25)
    ax.set_xlabel(f"Savings per day, {baseline} cost minus {other} cost ($)")
    ax.set_ylabel("Days")
    ax.set_title(f"Distribution of paired daily savings, {other} vs {baseline}, baseline case")
    fig.tight_layout()
    fig.savefig(out / f"2_savings_distribution_{baseline}_vs_{other}.png")
    plt.close(fig)


def fig_savings_by_case(daily, out, policies=("P1", "P2"), reference="P1"):
    others = [p for p in policies if p != reference]
    cases = [c for c in CASES if c[0] in set(daily.case)]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    offs, _ = _offsets(len(others), 0.5)
    top = 0.0
    for off, pol in zip(offs, others):
        for i, (case, _) in enumerate(cases):
            s = paired(daily, reference, pol, case)
            if s.empty:
                continue
            m, lo, hi = ci(s)
            p_ref = daily[(daily.case == case) & (daily.policy == reference)].total_cost_dollars.mean()
            ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], fmt="o", color=color(pol, policies), ms=7,
                        ecolor=INK2, capsize=3, label=pol if i == 0 else None)
            ax.text(i + off + 0.06, m, f"{100 * m / p_ref:.0f}%", va="center", fontsize=7, color=INK)
            top = max(top, hi)
    ax.set_xticks(range(len(cases)), [f"CV {cv}" for _, cv in cases])
    ax.set_xlim(-0.5, len(cases) - 0.3)
    ax.set_ylim(min(0, ax.get_ylim()[0]), top * 1.2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel(f"Mean savings over {reference} per day ($)")
    ax.set_title(f"Paired savings over {reference} by order-size variability")
    if len(others) > 1:
        ax.legend(loc="upper right")
    fig.text(0.01, 0.01, f"Points: mean of paired days; bars: 95% CI; labels: % of {reference} cost.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "3_savings_by_case.png")
    plt.close(fig)


def fig_netting_scatter(daily, out, policy="P2", baseline="P1"):
    base = daily[daily.case == "baseline"]
    w = base.pivot_table(index="seed", columns="policy", values=["total_cost_dollars", "netting_rate"])
    sav = w["total_cost_dollars"][baseline] - w["total_cost_dollars"][policy]
    rate = 100 * w["netting_rate"][policy]
    r = np.corrcoef(rate, sav)[0, 1]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.scatter(rate, sav, s=10, color=color(policy), alpha=0.55, linewidths=0)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel(f"{policy}: share of scheduled shares netted internally (%)")
    ax.set_ylabel(f"Savings per day vs {baseline} ($)")
    ax.set_title(f"Daily savings against netting rate, {policy}, baseline case")
    ax.text(0.02, 0.95, f"Correlation r = {r:.2f}; each dot is one day", transform=ax.transAxes,
            va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(out / f"4_savings_vs_netting_{policy}.png")
    plt.close(fig)


def fig_types(types, out, policies=("P1", "P2")):
    base = types[types.case == "baseline"]
    order = [t[0] for t in TYPES]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(order))
    offs, w = _offsets(len(policies))
    for off, pol in zip(offs, policies):
        d = base[base.policy == pol]
        cents = [100 * d[d.trader_type == k].cost_dollars.sum() / d[d.trader_type == k].scheduled_shares.sum()
                 for k in order]
        ax.bar(x + off, cents, w, color=color(pol, policies), label=pol)
    ax.set_xticks(x, order)
    ax.set_ylabel("Cost per requested share (cents)")
    ax.set_title("Cost per share by trader type, baseline case")
    ax.legend(loc="upper right", ncol=len(policies))
    fig.text(0.01, 0.01, "Desk allocation to trader types is provisional.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "5_cost_per_share_by_type.png")
    plt.close(fig)


def fig_intraday(day_profile, out):
    pols = [c[:-4] for c in day_profile.columns if c.endswith("_ext")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ends = []
    for p in pols:
        ax.plot(day_profile.bucket, day_profile[f"{p}_ext"], color=color(p, pols), lw=2)
        ends.append([day_profile[f"{p}_ext"].iloc[-1], p])
    # keep end labels apart
    ends.sort()
    span = max(day_profile[[f"{p}_ext" for p in pols]].max()) or 1
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.06 * span)
    for y, p in ends:
        ax.text(79, y, f" {p}", color=INK, va="center", fontsize=9)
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
    ax.barh(y, rob.savings, 0.5, color=COLORS["P2"],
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


def fig_inventory(runs, out):
    """Desk inventory through the day: mean and 10-90% band, for policies that report it."""
    pols = [p for p, dl in runs.items() if dl and dl[0][0] and "desk_inventory_end" in dl[0][0][0]]
    # A desk that never holds inventory (P2) is shown only beside one that does.
    if not any(b["desk_inventory_end"] for p in pols for buckets, _ in runs[p] for b in buckets):
        return False
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for p in pols:
        inv = np.array([[b["desk_inventory_end"] for b in buckets] for buckets, _ in runs[p]], dtype=float)
        lo, hi = np.percentile(inv, [10, 90], axis=0)
        x = np.arange(1, inv.shape[1] + 1)
        ax.fill_between(x, lo, hi, color=color(p, pols), alpha=0.2, linewidth=0)
        ax.plot(x, inv.mean(axis=0), color=color(p, pols), lw=2, label=p)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Five-minute bucket")
    ax.set_ylabel("Desk inventory, end of bucket (shares)")
    ax.set_title("Desk inventory through the day")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.01, "Line: mean; band: 10th-90th percentile of days.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "8_desk_inventory.png")
    plt.close(fig)
    return True


def fig_fill_delay(delays, out):
    """Completion delay per original order by trader type, for policies that report it."""
    if delays.empty:
        return False
    pols = sorted(delays.policy.unique())
    order = [t[0] for t in TYPES]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    offs, w = _offsets(len(pols), 0.7)
    for off, p in zip(offs, pols):
        data = [delays[(delays.policy == p) & (delays.trader_type == k)].delay.values for k in order]
        bp = ax.boxplot(data, positions=np.arange(len(order)) + off, widths=w, patch_artist=True,
                        showfliers=False, medianprops=dict(color=INK))
        for box in bp["boxes"]:
            box.set(facecolor=color(p, pols), edgecolor=INK2)
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("Buckets from arrival to completion")
    ax.set_title("Order completion delay by trader type")
    fig.tight_layout()
    fig.savefig(out / "9_fill_delay_by_type.png")
    plt.close(fig)
    return True


def fig_solve_time(runs, out, limit_seconds=300.0):
    pols = [p for p, dl in runs.items() if dl and dl[0][0] and "solve_seconds" in dl[0][0][0]]
    if not pols:
        return False
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for p in pols:
        secs = [b["solve_seconds"] for buckets, _ in runs[p] for b in buckets]
        ax.hist(secs, bins=40, color=color(p, pols), alpha=0.85, label=p)
    ax.axvline(limit_seconds, color=INK, lw=1, ls="--")
    ax.text(limit_seconds, ax.get_ylim()[1] * 0.9, " five-minute limit", fontsize=8, color=INK)
    ax.set_xlabel("Solve time per bucket (seconds)")
    ax.set_ylabel("Buckets")
    ax.set_title("Optimizer solve time per bucket")
    fig.tight_layout()
    fig.savefig(out / "10_solve_time.png")
    plt.close(fig)
    return True


# ---------------------------------------------------------------- tables

def metric_table(daily, types, policies=("P1", "P2"), baseline="P1") -> pd.DataFrame:
    """One row per case and policy; savings are paired against ``baseline`` and against P1."""
    rows = []
    for case, cv in CASES:
        d = daily[daily.case == case]
        if d.empty:
            continue
        t = types[types.case == case]
        for pol in policies:
            p = d[d.policy == pol]
            if p.empty:
                continue
            row = {
                "case": case, "cv": cv, "policy": pol, "days": len(p),
                "failed_days": int((p.status != "ok").sum()) if "status" in p else 0,
                "cost_per_day": p.total_cost_dollars.mean(), "cost_sd": p.total_cost_dollars.std(),
                "fees": p.fee_dollars.mean(), "current_impact": p.current_impact_cost_dollars.mean(),
                "old_impact": p.old_impact_cost_dollars.mean(),
                "holding": p.holding_cost_dollars.fillna(0).mean() if "holding_cost_dollars" in p else 0.0,
                "cost_bps": p.cost_basis_points.mean(),
                "netting_rate_pct": 100 * p.netting_rate.mean(), "external_shares": p.external_shares.mean(),
            }
            for ref in dict.fromkeys([baseline, "P1"]):
                if pol == ref or ref not in policies:
                    continue
                s = paired(d, ref, pol)
                m, lo, hi = ci(s)
                ref_cost = d[d.policy == ref].total_cost_dollars.mean()
                row.update({
                    f"savings_vs_{ref}": m, f"savings_vs_{ref}_ci_low": lo, f"savings_vs_{ref}_ci_high": hi,
                    f"savings_vs_{ref}_pct": 100 * m / ref_cost,
                    f"days_cheaper_than_{ref}_pct": 100 * (s > 0).mean(),
                    f"worst_day_vs_{ref}": s.min(),
                })
                worse = [k for k, *_ in TYPES
                         if t[(t.policy == pol) & (t.trader_type == k)].cost_dollars.sum()
                         > t[(t.policy == ref) & (t.trader_type == k)].cost_dollars.sum()]
                row[f"types_worse_than_{ref}"] = ",".join(worse) or "none"
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="results/tables/p1_p2_comparison")
    parser.add_argument("--policies", nargs="+", help="models to compare (default: all in the input)")
    parser.add_argument("--baseline", default="P1", help="reference for paired savings")
    parser.add_argument("--runner", action="append", default=[],
                        help="NAME=module:function, a bucket-level runner for a policy that is not built in")
    parser.add_argument("--robustness-days", type=int, default=1000)
    parser.add_argument("--intraday-days", type=int, default=200)
    args = parser.parse_args()

    for spec in args.runner:
        name, target = spec.split("=", 1)
        module, fn = target.split(":", 1)
        register_runner(name, getattr(importlib.import_module(module), fn))

    src = Path(args.input)
    daily = pd.read_csv(src / "daily_results.csv")
    types = pd.read_csv(src / "type_daily_results.csv")
    checks = pd.read_csv(src / "accounting_checks.csv")
    policies = args.policies or available_policies(daily)
    missing = [p for p in policies if p not in set(daily.policy)]
    if missing or args.baseline not in policies:
        parser.error(f"not in the input: {missing or [args.baseline]}; available: {available_policies(daily)}")
    others = [p for p in policies if p != args.baseline]

    tables = Path("results/tables/p2_analysis")
    figures = Path("results/figures/p2_analysis")
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    reliability = {
        "policies": policies, "baseline": args.baseline,
        "day_runs": int(len(daily[daily.policy.isin(policies)])),
        "failed_runs": int((daily[daily.policy.isin(policies)].status != "ok").sum()),
        "quantity_checks_passed": int((checks.quantity_check == "passed").sum()),
        "quantity_checks_total": int(len(checks)),
    }
    for o in others:
        s = paired(daily, args.baseline, o, "baseline")
        if len(s) < 2:
            parser.error(f"{o} has fewer than two successful baseline days paired with {args.baseline}; "
                         f"see the status and error columns of daily_results.csv")
        reliability[f"standard_error_{args.baseline}-{o}_baseline"] = float(s.std(ddof=1) / math.sqrt(len(s)))

    metrics = metric_table(daily, types, policies, args.baseline)
    metrics.to_csv(tables / "metrics.csv", index=False)
    (tables / "reliability.json").write_text(json.dumps(reliability, indent=2))

    fig_components(daily, figures, policies)
    for o in others:
        fig_savings_hist(daily, figures, args.baseline, o)
    fig_savings_by_case(daily, figures, policies, "P1" if "P1" in policies else args.baseline)
    for o in others:
        if (daily[daily.policy == o].netting_rate > 0).any():
            fig_netting_scatter(daily, figures, o, args.baseline)
    fig_types(types, figures, policies)

    runs = bucket_runs(args.intraday_days, policies)
    profile = intraday(args.intraday_days, policies, runs)
    profile.to_csv(tables / "intraday_profile.csv", index=False)
    fig_intraday(profile, figures)
    extras = desk_extras(runs)
    if extras.shape[1] > 2:
        extras.to_csv(tables / "desk_extras.csv", index=False)
    drawn = [fig_inventory(runs, figures), fig_fill_delay(fill_delays(runs), figures), fig_solve_time(runs, figures)]

    if {"P1", "P2"} <= set(policies) and args.robustness_days > 0:
        rob = robustness(args.robustness_days, daily)
        rob.to_csv(tables / "robustness.csv", index=False)
        fig_robustness(rob, figures)

    pd.set_option("display.width", 200)
    print(json.dumps(reliability, indent=2))
    print(metrics.set_index(["case", "policy"]).T.to_string())
    no_runner = [p for p in policies if p not in RUNNERS]
    if no_runner:
        print(f"No bucket-level runner for {no_runner}: intraday and desk figures skip them (use --runner).")
    print(f"P3 figures drawn (inventory, fill delay, solve time): {drawn}")
    print(f"Figures: {figures}")


if __name__ == "__main__":
    main()
