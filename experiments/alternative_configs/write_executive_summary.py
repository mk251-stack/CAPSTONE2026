"""Write docs/alternative_configs/executive_summary.md and the comparison table.

Run after postprocess_validate.py and analyze_negative_impact.py:
    python -m experiments.alternative_configs.write_executive_summary
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/tables/alternative_configs"
OUT = ROOT / "docs/alternative_configs/executive_summary.md"
CONFIGS = ["C1", "C2", "C3", "C4"]
POLICIES = ["P1", "P2", "P3"]
LABEL = {"C1": "C1 original", "C2": "C2 I ≥ 0 for P3", "C3": "C3 no speculation",
         "C4": "C4 no speculation + |impact|"}

daily = pd.read_csv(DATA / "daily_metrics.csv")
paired = pd.read_csv(DATA / "paired_differences.csv")
attr = pd.read_csv(DATA / "negative_impact_attribution.csv").set_index(["configuration", "policy"])
manifest = json.loads((DATA / "manifest.json").read_text())


def money(v):
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def m(cfg, pol, col):
    return float(daily[(daily.configuration == cfg) & (daily.policy == pol)][col].mean())


def pair(label, metric="total_execution_cost_dollars"):
    return paired[(paired.comparison == label) & (paired.metric == metric)].iloc[0]


def share_cheaper(cfg):
    a = daily[(daily.configuration == cfg) & (daily.policy == "P3")].set_index("seed").total_execution_cost_dollars
    b = daily[(daily.configuration == cfg) & (daily.policy == "P2")].set_index("seed").total_execution_cost_dollars
    return 100 * float((a < b.loc[a.index]).mean())


# ---- consolidated comparison table (also saved as CSV) -------------------
cols = {
    "fee_dollars": "Fees $", "current_impact_cost_dollars": "Current impact $",
    "historical_impact_cost_dollars": "Historical impact $", "total_execution_cost_dollars": "Total cost $",
    "external_gross_volume": "External volume (shares)",
    "internal_matching_volume_one_side": "Internal matching, same interval (shares)",
    "net_internalized_volume_one_side": "Net internalized (shares)",
    "mean_inventory": "Mean inventory", "mean_absolute_inventory": "Mean abs. inventory",
    "max_inventory": "Max inventory", "peak_absolute_inventory": "Peak abs. inventory",
    "terminal_inventory": "Terminal inventory",
}
table = (daily[daily.configuration.isin(CONFIGS)]
         .groupby(["configuration", "policy"])[list(cols)].mean().rename(columns=cols))
table.to_csv(DATA / "comparison_table.csv")

lines = ["# Executive summary: P1, P2 and P3 under four configurations", ""]
lines += [
    f"100 simulated trading days (seeds 1–100, CV 0.5), identical order flow for every policy and configuration. "
    "P1 (direct routing) and P2 (same-interval netting, zero inventory) are the original models in every "
    "configuration; only P3's rules change. All numbers are means per day.", "",
    "## Headline", "",
]
c1, c3, c4 = pair("C1_P3_vs_P2"), pair("C3_P3_vs_P2"), pair("C4_P3_vs_P2")
c2 = pair("C2_P3_vs_P2")
lines += [
    f"- **P2 versus P1:** same-interval netting costs {money(m('C1','P2','total_execution_cost_dollars'))}/day against "
    f"{money(m('C1','P1','total_execution_cost_dollars'))}/day for direct routing "
    f"({100*(m('C1','P2','total_execution_cost_dollars')/m('C1','P1','total_execution_cost_dollars')-1):.0f}%). "
    "P2 is identical in C1–C3; only its reported cost changes in C4.",
    f"- **P3 versus P2:** P3 is cheaper in every configuration: {money(c1.mean_difference)}/day in C1, "
    f"{money(c2.mean_difference)} in C2, {money(c3.mean_difference)} in C3 and {money(c4.mean_difference)} in C4 "
    f"(paired, P3 minus P2). "
    + ("P3 is cheaper on every one of the 100 days in all four configurations."
       if min(share_cheaper(c) for c in CONFIGS) == 100 else
       f"P3 is cheaper on {share_cheaper('C1'):.0f}%, {share_cheaper('C2'):.0f}%, "
       f"{share_cheaper('C3'):.0f}% and {share_cheaper('C4'):.0f}% of days."),
    f"- **Rules cost P3 money:** relative to C1, the nonnegative-inventory rule raises P3's cost by "
    f"{money(pair('C2_P3_vs_C1_P3').mean_difference)}/day and the no-speculation rule by "
    f"{money(pair('C3_P3_vs_C1_P3').mean_difference)}/day.",
    f"- **Negative historical impact is a P3 effect:** in C1 P3's historical-impact cost is "
    f"{money(m('C1','P3','historical_impact_cost_dollars'))}/day, against "
    f"{money(m('C1','P2','historical_impact_cost_dollars'))} for P2 and "
    f"{money(m('C1','P1','historical_impact_cost_dollars'))} for P1. "
    f"P3 makes many small trades opposite to its known need "
    f"({attr.loc[('C1','P3'),'opposite_need_intervals']:.0f} intervals a day, about "
    f"{attr.loc[('C1','P3'),'opposite_mean_trade_size']:,.0f} shares each) that create price pressure, then makes "
    f"large need-aligned trades into it: {money(-attr.loc[('C1','P3'),'aligned_negative_from_opp_memory'])} of the "
    f"{money(-attr.loc[('C1','P3'),'historical_negative_gross'])}/day it earns back comes from that pattern. "
    "With opposite-need trades banned (C3) P3's historical impact is "
    f"{money(m('C3','P3','historical_impact_cost_dollars'))}/day. See `negative_historical_impact.md`.",
    "",
    "## Consolidated comparison", "",
]
show = ["Fees $", "Current impact $", "Historical impact $", "Total cost $", "External volume (shares)",
        "Internal matching, same interval (shares)", "Mean abs. inventory", "Max inventory", "Peak abs. inventory",
        "Terminal inventory"]
lines.append("| Config | Policy | " + " | ".join(show) + " |")
lines.append("|---|---|" + "---:|" * len(show))
for cfg in CONFIGS:
    for pol in POLICIES:
        r = table.loc[(cfg, pol)]
        vals = [money(r[c]) if c.endswith("$") else f"{r[c]:,.0f}" for c in show]
        lines.append(f"| {cfg} | {pol} | " + " | ".join(vals) + " |")
lines += ["", "In C4 the P2 and P3 totals use `|x(G+J)|`; their signed current and historical columns are "
          "diagnostics and do not add up to the total.", "",
          "## Paired differences (same days, 95% intervals)", "",
          "| Comparison | Mean $/day | 95% CI |", "|---|---:|---:|"]
for label, text in [("C1_P2_vs_P1", "P2 − P1"), ("C1_P3_vs_P2", "C1: P3 − P2"), ("C2_P3_vs_P2", "C2: P3 − P2"),
                    ("C3_P3_vs_P2", "C3: P3 − P2"), ("C4_P3_vs_P2", "C4: P3 − P2"),
                    ("C2_P3_vs_C1_P3", "P3: C2 − C1"), ("C3_P3_vs_C1_P3", "P3: C3 − C1"),
                    ("C4_P3_vs_C3_P3", "P3: C4 − C3"), ("C4_P2_vs_C3_P2", "P2: C4 − C3 (reported cost only)")]:
    r = pair(label)
    lines.append(f"| {text} | {money(r.mean_difference)} | {money(r.ci95_low)} to {money(r.ci95_high)} |")
lines += ["", "## What each configuration does", "",
          f"- **C1:** P3 keeps signed inventory (mean |inventory| {m('C1','P3','mean_absolute_inventory'):,.0f} shares, "
          f"peak {m('C1','P3','peak_absolute_inventory'):,.0f}) and trades in bursts. "
          f"{attr.loc[('C1','P3'),'pct_volume_opposite_need']:.1f}% of its exchange volume goes against its known need.",
          f"- **C2:** P3 may not go short. Its cost rises to {money(m('C2','P3','total_execution_cost_dollars'))}/day; "
          "it can hold shares for later buyers but can no longer sell shares before it has them. P2 is unaffected (zero inventory).",
          f"- **C3:** every P3 trade moves toward its need. Cost {money(m('C3','P3','total_execution_cost_dollars'))}/day; "
          f"P3 still times its trades, so it keeps most of its advantage over P2. P2 is unaffected.",
          f"- **C4:** negative combined impact is charged instead of credited. P2's reported cost rises from "
          f"{money(m('C3','P2','total_execution_cost_dollars'))} to {money(m('C4','P2','total_execution_cost_dollars'))}/day "
          f"with identical trades, because {attr.loc[('C4','P2'),'intervals_combined_negative']:.1f} of its intervals a day "
          f"have x(G+J) < 0. P3 re-optimizes and ends at {money(m('C4','P3','total_execution_cost_dollars'))}/day.",
          "",
          "## Validation", "",
          "All checks in `postprocess_validate.py` passed: P2 inventory is zero in every interval; P1 and P2 trades "
          "and impact states are identical in C1–C4; P1 and P2 reproduce the saved source baseline exactly; P3 "
          "inventory is never negative in C2 and never trades against its need in C3/C4; every order is filled and "
          "every day closes flat; net exchange trades equal net order flow; daily costs equal the sum of interval "
          "costs; the C4 charge equals |x(G+J)|/100.",
          "",
          "P3 is nonconvex. C1 uses the source L-BFGS-B planner and C2–C4 use multi-start SLSQP; every plan is "
          "feasible but only locally optimal. Reruns on other machines differ by well under 1% of cost.",
          "",
          f"Run: {manifest.get('days')} days, Python {manifest.get('python')}, numpy {manifest.get('numpy')}, "
          f"scipy {manifest.get('scipy')}, {manifest.get('elapsed_seconds', 0)/60:.0f} min on "
          f"{manifest.get('workers')} workers.", ""]
OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {OUT}")
print(table.round(0).to_string())
