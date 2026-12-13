"""Figures for the weighted P3 (C4) study. PNGs go to results/figures/weighted_p3/."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = ROOT / "results/figures/weighted_p3"
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"
ORDER = ["S1_impact_focused", "S2_impact_prioritized", "S3_balanced", "S4_fee_prioritized", "S5_fee_focused"]
LABEL = {"S1_impact_focused": "S1 Impact-focused\n(λ = 0)", "S2_impact_prioritized": "S2 Impact-prioritized\n(λ = 0.25)",
         "S3_balanced": "S3 Balanced\n(λ = 0.5)", "S4_fee_prioritized": "S4 Fee-prioritized\n(λ = 0.75)",
         "S5_fee_focused": "S5 Fee-focused\n(λ = 1)"}
SHORT = {k: v.split("\n")[0] for k, v in LABEL.items()}
# one hue, light (impact-weighted) to dark (fee-weighted); S5 in a contrasting orange
COLOR = {"S1_impact_focused": "#9cc3f0", "S2_impact_prioritized": "#5b9de6", "S3_balanced": "#257de0",
         "S4_fee_prioritized": "#0b4a8f", "S5_fee_focused": "#d9622b"}


def setup():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 12,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 12, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "text.parse_math": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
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


def cost_by_scenario(d, name="01_cost_by_scenario"):
    m = d.groupby("scenario")[["fee", "impact_abs", "total_cost"]].mean().reindex(ORDER)
    se = d.groupby("scenario").total_cost.std().reindex(ORDER) / np.sqrt(d.seed.nunique())
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(len(ORDER))
    cols = [COLOR[s] for s in ORDER]
    ax.bar(x, m.fee, width=0.6, color=cols, alpha=0.45, edgecolor="white", lw=2, zorder=2)
    ax.bar(x, m.impact_abs, bottom=m.fee, width=0.6, color=cols, edgecolor="white", lw=2, zorder=2,
           yerr=1.96 * se, error_kw=dict(ecolor=INK2, capsize=4, lw=1))
    for xi, s in zip(x, ORDER):
        ax.text(xi, m.total_cost[s] + 1.96 * se[s] + 25, dollars(m.total_cost[s]), ha="center", va="bottom",
                fontsize=13, fontweight="bold")
        ax.text(xi, m.fee[s] / 2, f"fees {dollars(m.fee[s])}", ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks(x, [LABEL[s] for s in ORDER])
    ax.set_ylabel("Mean cost per day (fees + absolute impact)")
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_ylim(0, m.total_cost.max() * 1.18)
    _finish(fig, name, "Total cost by weighting scenario",
            "Light = transaction fees, dark = absolute-value market impact; 100 days, CV 0.5, all under C4 rules")


def tradeoff(d, c4_ref=None, name="02_fee_impact_tradeoff"):
    m = d.groupby("scenario")[["fee", "impact_abs"]].mean().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.grid(axis="x", visible=True)
    for s in ORDER:
        ax.scatter(m.fee[s], m.impact_abs[s], s=170, color=COLOR[s], edgecolor="white", lw=1.5, zorder=3)
    # label the overlapping S1-S4 cluster once, S5 separately
    cl = m.loc[ORDER[:4]]
    ax.annotate("S2–S4 (λ = 0.25 to 0.75): same minimiser as S1;\nthe spread is solver noise", (m.fee.iloc[3], m.impact_abs.iloc[3]),
                textcoords="offset points", xytext=(18, 40), fontsize=11.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("S5 fee-focused (λ = 1)", (m.fee.iloc[-1], m.impact_abs.iloc[-1]), textcoords="offset points",
                xytext=(14, -4), fontsize=11.5, color=COLOR["S5_fee_focused"], fontweight="bold")
    if c4_ref is not None:
        ax.scatter([c4_ref[0]], [c4_ref[1]], marker="D", s=26, color=INK, zorder=4)
        ax.annotate("S1 and the final C4 model\n(same point)", c4_ref, textcoords="offset points", xytext=(-150, 40),
                    fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Transaction fees ($/day)"); ax.set_ylabel("Absolute-value impact ($/day)")
    ax.xaxis.set_major_formatter(FuncFormatter(dollars)); ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    lo_f, hi_f = m.fee.min(), m.fee.max()
    ax.set_xlim(lo_f - 4, hi_f + 9)
    lo_i, hi_i = m.impact_abs.min(), m.impact_abs.max()
    ax.set_ylim(lo_i - 0.12 * (hi_i - lo_i), hi_i + 0.1 * (hi_i - lo_i))
    _finish(fig, name, "Fees against market impact for each weighting",
            "Mean per day. Lower-left is better on both")


def decision_difference(iv, name="03_decision_difference"):
    base = iv[iv.scenario == ORDER[0]].set_index(["seed", "interval"]).x
    rows = []
    for s in ORDER[1:]:
        z = iv[iv.scenario == s].set_index(["seed", "interval"]).x
        diff = (z - base.loc[z.index]).abs()
        traded = (z.abs() + base.loc[z.index].abs()) > 1.0
        rows.append(dict(scenario=s, share_same=100 * float((diff[traded] < 1.0).mean()),
                         mean_abs_diff=float(diff.mean())))
    r = pd.DataFrame(rows).set_index("scenario")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    y = np.arange(len(r))[::-1]
    ax.barh(y, r.share_same, color=[COLOR[s] for s in r.index], height=0.6, zorder=2)
    for yi, s in zip(y, r.index):
        ax.text(r.share_same[s] + 1, yi, f"{r.share_same[s]:.1f}% of trades within 1 share of S1",
                va="center", fontsize=11.5)
    ax.set_yticks(y, [SHORT[s] for s in r.index])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlim(0, 135); ax.set_xlabel("Exchange trades equal to the impact-focused plan (%)")
    _finish(fig, name, "How far each weighting moves P3's trades from the impact-only plan",
            "Intervals where either plan trades; same 100 days")
    return r


def trading_pattern(iv, seed=1, scenarios=("S1_impact_focused", "S3_balanced", "S5_fee_focused"),
                    name="04_trading_pattern_seed1"):
    fig, axs = plt.subplots(len(scenarios), 1, figsize=(12, 2.3 * len(scenarios) + 0.6), sharex=True, sharey=True)
    for ax, s in zip(axs, scenarios):
        z = iv[(iv.scenario == s) & (iv.seed == seed)].sort_values("interval")
        ax.bar(z.interval, z.x / 1000, width=0.75, color=COLOR[s], zorder=2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(SHORT[s], fontsize=12)
    axs[-1].set_xlabel(f"Five-minute interval (seed {seed})")
    axs[len(axs) // 2].set_ylabel("Exchange trade (thousand shares)")
    _finish(fig, name, "P3's exchange trades through one day",
            "Impact-focused and balanced trade in bursts; fee-focused spreads the need evenly over the remaining intervals")


def inventory_profile(iv, name="05_inventory_profile"):
    fig, ax = plt.subplots(figsize=(12, 5.0))
    for s in ("S1_impact_focused", "S3_balanced", "S5_fee_focused"):
        z = iv[iv.scenario == s].assign(a=lambda t: t.inventory.abs()).groupby("interval").a.mean() / 1000
        ax.plot(z.index, z.values, color=COLOR[s], lw=2.6, label=SHORT[s])
    ax.set_xlabel("Five-minute interval"); ax.set_ylabel("Mean absolute inventory\n(thousand shares)")
    ax.set_xticks([1, 13, 26, 39, 52, 65, 78]); ax.legend(loc="upper left")
    _finish(fig, name, "Inventory carried through the day", "Mean over 100 days of |inventory| after each interval")


def volume_profile(iv, name="06_cumulative_volume"):
    fig, ax = plt.subplots(figsize=(12, 5.0))
    for s in ("S1_impact_focused", "S3_balanced", "S5_fee_focused"):
        z = iv[iv.scenario == s].assign(a=lambda t: t.x.abs()).pivot_table(index="interval", columns="seed", values="a").cumsum().mean(axis=1) / 1000
        ax.plot(z.index, z.values, color=COLOR[s], lw=2.6, label=f"{SHORT[s]}: {z.values[-1]:,.1f}k")
    ax.set_xlabel("Five-minute interval"); ax.set_ylabel("Shares sent to the exchange\n(thousands, cumulative)")
    ax.set_xticks([1, 13, 26, 39, 52, 65, 78]); ax.legend(loc="upper left")
    _finish(fig, name, "When P3 sends its volume to the exchange", "Mean over 100 days")
