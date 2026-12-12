"""Presentation figures for the final P1 / P2 / P3-C4 comparison.

All costs use the absolute-value impact convention; see run_final_comparison.py.
PNGs are written to results/figures/final_comparison/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = ROOT / "results/figures/final_comparison"
POLICIES = ["P1", "P2", "P3"]
COLORS = {"P1": "#9a9a9a", "P2": "#f47230", "P3": "#257de0"}
LABELS = {"P1": "P1 Direct Routing", "P2": "P2 Schedule Netting", "P3": "P3 Optimization (C4)"}
SHORT = {"P1": "P1\nDirect Routing", "P2": "P2\nSchedule Netting", "P3": "P3\nOptimization (C4)"}
CASE_LABEL = {"low": "Low size variation (CV 0.25)", "baseline": "Baseline (CV 0.5)",
              "high": "High size variation (CV 1.0)"}
CASES = ["baseline", "low", "high"]
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def setup():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 12, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK2,
        "xtick.labelsize": 12, "ytick.labelsize": 11, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 11, "figure.facecolor": "white",
        "axes.facecolor": "white", "text.parse_math": False,
    })


def dollars(v, _=None):
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def _finish(fig, name, title, subtitle=None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK, y=1.0)
    if subtitle:
        fig.text(0.01, 0.945, subtitle, ha="left", va="top", fontsize=11.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if subtitle else 0.94))
    fig.savefig(FIGDIR / f"{name}.png")
    plt.show()


def means(d):
    """Mean per case and policy with a 95% interval for total cost."""
    g = d.groupby(["case", "policy"])
    m = g[["fee", "impact_abs", "total_abs", "impact_signed", "total_signed", "external_shares",
           "internal_matched", "matched_same_interval", "client_shares", "final_inventory"]].mean()
    se = g.total_abs.std() / np.sqrt(g.total_abs.count())
    m["ci95"] = 1.96 * se
    return m


def summary_table(d, case="baseline"):
    m = means(d).loc[case]
    rows = {
        "Transaction fees ($/day)": m.fee.map(dollars),
        "Market-impact costs, absolute value ($/day)": m.impact_abs.map(dollars),
        "Total cost ($/day)": m.total_abs.map(dollars),
        "Internal matching (% of client shares)": (100 * 2 * m.internal_matched / m.client_shares).map(
            lambda v: f"{v:.1f}%"),
        "External shares traded (per day)": m.external_shares.map(lambda v: f"{v:,.0f}"),
        "Total shares internally matched (per day)": m.internal_matched.map(lambda v: f"{v:,.0f}"),
        "Final inventory (shares)": m.final_inventory.map(lambda v: f"{abs(v):,.0f}"),
    }
    t = pd.DataFrame(rows).T[POLICIES]
    t.columns = [LABELS[p].replace("P1 ", "P1 – ").replace("P2 ", "P2 – ").replace("P3 ", "P3 – ") for p in POLICIES]
    t.loc["Internal matching (% of client shares)", t.columns[0]] = "— (none)"
    t.loc["Total shares internally matched (per day)", t.columns[0]] = "— (none)"
    t.index.name = "Metric"
    return t


def savings(d):
    m = means(d).total_abs.unstack()
    out = pd.DataFrame({
        "P1 total": m.P1, "P2 total": m.P2, "P3 total": m.P3,
        "P2 savings vs P1 (%)": 100 * (m.P1 - m.P2) / m.P1,
        "P3 savings vs P1 (%)": 100 * (m.P1 - m.P3) / m.P1,
        "P3 savings vs P2 (%)": 100 * (m.P2 - m.P3) / m.P2,
        "P3 saves vs P2 ($/day)": m.P2 - m.P3,
    })
    return out.loc[[c for c in CASES if c in out.index]]


def main_comparison(d, case="baseline", name="A_total_cost"):
    m = means(d).loc[case]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    x = np.arange(3)
    vals = [m.total_abs[p] for p in POLICIES]
    ax.bar(x, vals, width=0.58, color=[COLORS[p] for p in POLICIES],
           yerr=[m.ci95[p] for p in POLICIES], error_kw=dict(ecolor=INK2, capsize=5, lw=1.2), zorder=2)
    p1 = vals[0]
    for xi, p, v in zip(x, POLICIES, vals):
        ax.text(xi, v + m.ci95[p] + p1 * 0.025, dollars(v), ha="center", va="bottom",
                fontsize=17, fontweight="bold", color=INK)
        if p != "P1":
            ax.text(xi, v / 2, f"−{100 * (p1 - v) / p1:.0f}%\nvs P1", ha="center", va="center",
                    fontsize=12.5, color="white", fontweight="bold")
    ax.set_xticks(x, [SHORT[p] for p in POLICIES])
    ax.set_ylabel("Mean total cost per day ($)")
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_ylim(0, p1 * 1.18)
    n = int(d[d.case == case].seed.nunique())
    _finish(fig, name, "Total execution cost: P1 vs P2 vs P3",
            f"Fees + absolute-value market impact, {CASE_LABEL[case]}, mean of {n} identical days; "
            "bars show 95% confidence intervals")


def cases_comparison(d, name="A2_total_cost_by_case"):
    m = means(d)
    cases = [c for c in ["baseline", "low", "high"] if c in m.index.get_level_values(0)]
    fig, axs = plt.subplots(1, len(cases), figsize=(15, 5.6), sharey=True)
    top = m.total_abs.max() * 1.18
    for ax, c in zip(np.atleast_1d(axs), cases):
        r = m.loc[c]
        x = np.arange(3)
        ax.bar(x, [r.total_abs[p] for p in POLICIES], width=0.62, color=[COLORS[p] for p in POLICIES],
               yerr=[r.ci95[p] for p in POLICIES], error_kw=dict(ecolor=INK2, capsize=4, lw=1), zorder=2)
        for xi, p in zip(x, POLICIES):
            ax.text(xi, r.total_abs[p] + r.ci95[p] + top * 0.015, dollars(r.total_abs[p]), ha="center",
                    va="bottom", fontsize=12, fontweight="bold")
        ax.set_xticks(x, POLICIES)
        ax.set_title(CASE_LABEL[c])
        ax.set_ylim(0, top)
    np.atleast_1d(axs)[0].set_ylabel("Mean total cost per day ($)")
    np.atleast_1d(axs)[0].yaxis.set_major_formatter(FuncFormatter(dollars))
    s = savings(d)
    fig.legend(handles=[mpl.patches.Patch(color=COLORS[p], label=LABELS[p]) for p in POLICIES],
               loc="upper right", ncol=3)
    _finish(fig, name, "Results across order-size cases (absolute-value impact)",
            f"P2 cuts P1's cost by {s['P2 savings vs P1 (%)'].min():.0f}–{s['P2 savings vs P1 (%)'].max():.0f}%; "
            f"P3 (C4) cuts it by {s['P3 savings vs P1 (%)'].min():.0f}–{s['P3 savings vs P1 (%)'].max():.0f}%. "
            "100 days per case.")


def cost_breakdown(d, case="baseline", name="B_cost_breakdown"):
    m = means(d).loc[case]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    x = np.arange(3)
    fee = np.array([m.fee[p] for p in POLICIES])
    imp = np.array([m.impact_abs[p] for p in POLICIES])
    cols = [COLORS[p] for p in POLICIES]
    ax.bar(x, fee, width=0.58, color=cols, alpha=0.45, edgecolor="white", lw=2, zorder=2)
    ax.bar(x, imp, bottom=fee, width=0.58, color=cols, edgecolor="white", lw=2, zorder=2)
    for xi, f, i in zip(x, fee, imp):
        if f > (fee + imp).max() * 0.15:
            ax.text(xi, f / 2, f"Fees\n{dollars(f)}", ha="center", va="center", fontsize=11, color=INK)
        else:
            ax.annotate(f"Fees {dollars(f)}", (xi + 0.29, f / 2), xytext=(xi + 0.34, f / 2 + (fee + imp).max() * 0.05),
                        fontsize=11, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        ax.text(xi, f + i / 2, f"Impact\n{dollars(i)}", ha="center", va="center", fontsize=11.5,
                color="white", fontweight="bold")
        ax.text(xi, f + i + fee.max() * 0.08, dollars(f + i), ha="center", va="bottom", fontsize=15,
                fontweight="bold")
    ax.set_xticks(x, [SHORT[p] for p in POLICIES])
    ax.set_ylabel("Mean cost per day ($)")
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_ylim(0, (fee + imp).max() * 1.15)
    fee_cut = 100 * (fee[0] - fee[2]) / fee[0]
    imp_cut = 100 * (imp[0] - imp[2]) / imp[0]
    _finish(fig, name, "Where the savings come from",
            f"Light = transaction fees, dark = absolute-value market impact. P3 cuts fees by {fee_cut:.0f}% "
            f"and impact by {imp_cut:.0f}% relative to P1")


def relative_savings(d, name="C_relative_savings"):
    s = savings(d)
    fig, ax = plt.subplots(figsize=(12, 5.4))
    cases = list(s.index)
    y = np.arange(len(cases))[::-1]
    h = 0.26
    series = [("P2 savings vs P1 (%)", COLORS["P2"], "P2 vs P1"), ("P3 savings vs P1 (%)", COLORS["P3"], "P3 vs P1"),
              ("P3 savings vs P2 (%)", "#0b4a8f", "P3 vs P2")]
    for k, (col, c, lab) in enumerate(series):
        yy = y + (1 - k) * h
        ax.barh(yy, s[col], height=h * 0.9, color=c, label=lab, zorder=2)
        for yi, v in zip(yy, s[col]):
            ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, [CASE_LABEL[c] for c in cases])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("Cost savings (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right")
    b = s.loc["baseline"] if "baseline" in s.index else s.iloc[0]
    _finish(fig, name, "Relative savings",
            f"Baseline: P2 saves {b['P2 savings vs P1 (%)']:.0f}% vs P1, P3 saves {b['P3 savings vs P1 (%)']:.0f}% vs P1 "
            f"and a further {b['P3 savings vs P2 (%)']:.0f}% vs P2 ({dollars(b['P3 saves vs P2 ($/day)'])}/day)")


def convention_change(d, case="baseline", name="D_signed_vs_absolute"):
    m = means(d).loc[case]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    x = np.arange(3)
    w = 0.36
    s = [m.total_signed[p] for p in POLICIES]
    a = [m.total_abs[p] for p in POLICIES]
    ax.bar(x - w / 2, s, width=w, color=[COLORS[p] for p in POLICIES], alpha=0.4, zorder=2, label="Signed impact (original)")
    ax.bar(x + w / 2, a, width=w, color=[COLORS[p] for p in POLICIES], zorder=2, label="Absolute-value impact")
    for xi, sv, av in zip(x, s, a):
        ax.text(xi - w / 2, sv + 40, dollars(sv), ha="center", va="bottom", fontsize=10.5)
        ax.text(xi + w / 2, av + 40, dollars(av), ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        if abs(av - sv) > 0.5:
            ax.text(xi, max(av, sv) + max(a) * 0.09, f"+{dollars(av - sv)} (+{100 * (av - sv) / sv:.0f}%)",
                    ha="center", fontsize=11.5, color=INK, fontweight="bold")
        else:
            ax.text(xi, max(av, sv) + max(a) * 0.09, "already absolute (C4)", ha="center", fontsize=11, color=INK2)
    ax.set_xticks(x, [SHORT[p] for p in POLICIES])
    ax.set_ylabel("Mean total cost per day ($)")
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_ylim(0, max(a) * 1.22)
    h = [mpl.patches.Patch(color="#9a9a9a", alpha=0.4, label="Signed impact (original)"),
         mpl.patches.Patch(color="#9a9a9a", label="Absolute-value impact")]
    ax.legend(handles=h, loc="upper right")
    _finish(fig, name, "How the absolute-value convention changes reported cost",
            "Same trades, only the impact accounting changes. P3 C4 already optimizes the absolute-value cost")
