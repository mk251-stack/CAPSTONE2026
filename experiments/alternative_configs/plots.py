"""Figures for the matched-assumption P1/P2/P3 notebooks.

Presentation only: every function plots columns already computed by
``run_experiment.py`` / ``postprocess_validate.py``; nothing is recalculated
beyond means, quantiles and percentages for display.

Colour encodes the policy and nothing else, in every figure:
    P3 rolling optimizer  blue    #257de0
    P2 same-interval netting  orange  #f47230
    P1 direct routing     gray    #9a9a9a  (reference)
The blue/orange pair was checked with the dataviz palette validator (CVD and
normal-vision separation pass). Orange is below 3:1 contrast on white, so bar
values are always printed as text. Configurations are separated by position
or by panel, never by colour.

Each figure is shown inline and saved as a PNG under
``results/figures/configurations/<group>/`` for slides.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

COLORS = {"P1": "#9a9a9a", "P2": "#f47230", "P3": "#257de0"}
NAMES = {"P1": "P1 direct routing", "P2": "P2 netting", "P3": "P3 optimizer"}
CONFIGS = ["C1", "C2", "C3", "C4"]
CONFIG_NAMES = {
    "C1": "C1 Original",
    "C2": "C2 Nonnegative inventory",
    "C3": "C3 No speculation",
    "C4": "C4 No speculation + |impact|",
}
CONFIG_SHORT = {"C1": "C1\nOriginal", "C2": "C2\nI ≥ 0", "C3": "C3\nNo spec.",
                "C4": "C4\nNo spec.\n+ |impact|"}
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"

_FIGDIR = None


def setup(root, group):
    """Apply the shared style and choose where PNG copies are written."""
    global _FIGDIR
    _FIGDIR = Path(root) / "results" / "figures" / "configurations" / group
    _FIGDIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": 11, "axes.labelcolor": INK2,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 10,
        "lines.linewidth": 2.0, "figure.facecolor": "white", "axes.facecolor": "white",
        "text.parse_math": False,  # "$" in labels is a currency sign, not maths
    })


def _finish(fig, name, title=None, subtitle=None):
    h = fig.get_figheight()
    top = 1.0
    if title:
        fig.text(0.01, 1 - 0.10 / h, title, ha="left", va="top", fontsize=14.5, fontweight="bold", color=INK)
        top -= 0.42 / h
    if subtitle:
        fig.text(0.01, 1 - 0.46 / h, subtitle, ha="left", va="top", fontsize=10.5, color=INK2)
        top -= 0.30 / h
    fig.tight_layout(rect=(0, 0, 1, top - 0.08 / h))
    for leg in fig.legends:  # figure legends sit on the subtitle line, right-aligned
        leg.set_bbox_to_anchor((0.995, 1 - 0.08 / h), transform=fig.transFigure)
        leg._loc = 1
    if _FIGDIR is not None:
        fig.savefig(_FIGDIR / f"{name}.png")
    plt.show()


def _dollars(x, _=None):
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def _shares_k(x, _=None):
    return f"{x/1000:,.0f}k" if abs(x) >= 1000 else f"{x:,.0f}"


def _zero(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color="#7a7a7a", lw=0.9, zorder=1)


def _legend_handles(policies):
    return [mpl.patches.Patch(color=COLORS[p], label=NAMES[p]) for p in policies]


def _bar_labels(ax, bars, values, fmt=_dollars, inside_neg=False):
    ymin, ymax = ax.get_ylim()
    pad = (ymax - ymin) * 0.012
    for b, v in zip(bars, values):
        y = v
        ax.text(b.get_x() + b.get_width() / 2, y + (pad if v >= 0 else -pad), fmt(v),
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=INK)


def _grouped_bars(ax, table, policies, fmt=_dollars, width=0.36):
    """table: index = configurations, columns = policies."""
    x = np.arange(len(table.index))
    offsets = (np.arange(len(policies)) - (len(policies) - 1) / 2) * (width + 0.03)
    groups = []
    for off, p in zip(offsets, policies):
        bars = ax.bar(x + off, table[p].values, width, color=COLORS[p], zorder=2)
        groups.append((bars, table[p].values))
    lo = min(0, float(np.nanmin(table[policies].values)))
    hi = max(0, float(np.nanmax(table[policies].values)))
    span = hi - lo or 1
    ax.set_ylim(lo - (0.12 * span if lo < 0 else 0), hi + 0.12 * span)
    for bars, vals in groups:
        _bar_labels(ax, bars, vals, fmt)
    ax.set_xticks(x, [CONFIG_SHORT.get(c, c) for c in table.index])
    if lo < 0:
        _zero(ax)


# ---------------------------------------------------------------------------
# Overall comparison
# ---------------------------------------------------------------------------

def paired_advantage(pairs, primary, name="01_p3_minus_p2_paired"):
    """Dot + 95% CI of P3 minus P2 daily cost, one row per configuration."""
    pairs = pairs.copy()
    pairs["cfg"] = pairs.comparison.str.split("_").str[0]
    pairs = pairs.set_index("cfg").reindex(CONFIGS[::-1])
    p2 = primary[primary.policy == "P2"].groupby("display_configuration").total_execution_cost_dollars.mean()
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    y = np.arange(len(pairs))
    m = pairs.mean_difference.values
    ax.hlines(y, pairs.ci95_low, pairs.ci95_high, color=COLORS["P3"], lw=3, alpha=0.35, zorder=2)
    ax.scatter(m, y, s=90, color=COLORS["P3"], zorder=3, edgecolor="white", linewidth=1.5)
    for yi, (cfg, r) in zip(y, pairs.iterrows()):
        pct = 100 * r.mean_difference / p2[cfg]
        ax.text(r.ci95_low - 12, yi, f"{_dollars(r.mean_difference)}/day  ({pct:.0f}% vs P2)",
                ha="right", va="center", fontsize=10, color=INK)
    _zero(ax, "x")
    ax.set_yticks(y, [CONFIG_NAMES[c] for c in pairs.index])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.set_xlim(min(pairs.ci95_low.min() * 1.75, -50), max(60, pairs.ci95_high.max() + 60))
    ax.set_xlabel("P3 minus P2 cost on the same day ($/day) — left of zero favours P3")
    n = int(pairs.n.iloc[0]) if "n" in pairs else None
    if (pairs.ci95_high < 0).all():
        title = "P3 is cheaper than P2 in every configuration"
    elif (pairs.mean_difference < 0).all():
        title = "P3 is cheaper than P2 on average in every configuration"
    else:
        title = "P3 minus P2 daily cost by configuration"
    _finish(fig, name, title, f"Paired difference over the same {n or ''} days; "
            "bands show 95% confidence intervals".replace("same  days", "same days"))


def total_cost(primary, name="02_total_cost"):
    t = primary.groupby(["display_configuration", "policy"]).total_execution_cost_dollars.mean().unstack().reindex(CONFIGS)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    _grouped_bars(ax, t, ["P2", "P3"])
    ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.set_ylabel("Mean cost ($/day)")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    p1 = t["P1"].mean()
    _finish(fig, name, "Mean daily execution cost",
            f"For reference, P1 direct routing costs {_dollars(p1)}/day in every configuration (not drawn)")


def cost_components(primary, name="03_cost_components"):
    metrics = [("fee_dollars", "Fees"), ("current_impact_cost_dollars", "Current impact"),
               ("historical_impact_cost_dollars", "Historical impact (signed)")]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (m, label) in zip(axs, metrics):
        t = primary.groupby(["display_configuration", "policy"])[m].mean().unstack().reindex(CONFIGS)
        _grouped_bars(ax, t, ["P2", "P3"], width=0.34)
        ax.set_title(label)
        ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
        ax.tick_params(axis="x", labelsize=9)
    axs[0].set_ylabel("Mean $/day")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2, bbox_to_anchor=(1, 1.0))
    g = primary.groupby(["display_configuration", "policy"])[["current_impact_cost_dollars",
                                                              "historical_impact_cost_dollars"]].mean()
    p2, p3 = g.xs("P2", level="policy"), g.xs("P3", level="policy")
    lead = ("P3 pays more current impact but much less historical impact than P2"
            if ((p3.current_impact_cost_dollars > p2.current_impact_cost_dollars)
                & (p3.historical_impact_cost_dollars < p2.historical_impact_cost_dollars)).all()
            else "Mean daily cost by component")
    _finish(fig, name, "Where the cost comes from",
            lead + "; in C4 the charged impact is |x(G+J)|, so these signed parts are diagnostics")


def inventory_exposure(primary, name="04_inventory_exposure"):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    for ax, (m, label) in zip(axs, [("mean_absolute_inventory", "Mean |inventory| during the day"),
                                    ("peak_absolute_inventory", "Peak |inventory| during the day")]):
        for k, p in enumerate(["P2", "P3"]):
            for j, c in enumerate(CONFIGS):
                v = primary[(primary.display_configuration == c) & (primary.policy == p)][m]
                xpos = j + (k - 0.5) * 0.28
                q1, q3 = v.quantile([0.25, 0.75])
                ax.vlines(xpos, q1, q3, color=COLORS[p], lw=6, alpha=0.3, zorder=2)
                ax.scatter([xpos], [v.mean()], s=60, color=COLORS[p], zorder=3, edgecolor="white", lw=1.2)
                ax.text(xpos, q3 + 400, _shares_k(v.mean()), ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(4), [CONFIG_SHORT[c] for c in CONFIGS])
        ax.set_title(label); ax.yaxis.set_major_formatter(FuncFormatter(_shares_k))
        ax.set_ylim(0, None)
    axs[0].set_ylabel("Shares")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    _finish(fig, name, "How much inventory the desk carries",
            f"Dot = mean over {primary.seed.nunique()} days, band = middle 50% of days; "
            "P2 nets every interval, so it never holds inventory")


def _paths_panel(ax, df, seed, col, scale=1000, policies=("P2", "P3")):
    for p in policies:
        z = df[(df.seed == seed) & (df.policy == p)].sort_values("interval")
        ax.plot(z.interval, z[col] / scale, color=COLORS[p], lw=1.8, label=NAMES[p])
    _zero(ax)


def inventory_paths(primary_iv, seed=1, name="05_inventory_paths_seed1"):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7), sharex=True, sharey=True)
    for ax, c in zip(axs.flat, CONFIGS):
        _paths_panel(ax, primary_iv[primary_iv.display_configuration == c], seed, "inventory_end")
        ax.set_title(CONFIG_NAMES[c])
    for ax in axs[:, 0]:
        ax.set_ylabel("Inventory (thousand shares)")
    for ax in axs[1]:
        ax.set_xlabel("Five-minute interval")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    _finish(fig, name, f"Inventory through one trading day (seed {seed})",
            "Positive = desk holds shares, negative = desk owes shares; P2 stays at zero, P3 closes flat")


def inventory_profile(primary_iv, name="06_inventory_profile"):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7), sharex=True, sharey=True)
    for ax, c in zip(axs.flat, CONFIGS):
        df = primary_iv[primary_iv.display_configuration == c]
        for p in ["P2", "P3"]:
            g = df[df.policy == p].groupby("interval").inventory_end
            q = g.quantile([0.1, 0.9]).unstack() / 1000
            ax.fill_between(q.index, q[0.1], q[0.9], color=COLORS[p], alpha=0.10, lw=0)
            ax.plot(q.index, q[0.1], color=COLORS[p], lw=0.7, alpha=0.6)
            ax.plot(q.index, q[0.9], color=COLORS[p], lw=0.7, alpha=0.6)
            ax.plot(g.mean().index, g.mean() / 1000, color=COLORS[p], lw=2)
        _zero(ax); ax.set_title(CONFIG_NAMES[c])
    for ax in axs[:, 0]:
        ax.set_ylabel("Inventory (thousand shares)")
    for ax in axs[1]:
        ax.set_xlabel("Five-minute interval")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    _finish(fig, name, f"Typical inventory profile across {primary_iv.seed.nunique()} days",
            "Line = mean by interval, shaded band = 10th–90th percentile of days")


def external_volume(primary, name="07_external_volume"):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    t = primary.groupby(["display_configuration", "policy"]).external_gross_volume.mean().unstack().reindex(CONFIGS)
    _grouped_bars(axs[0], t, ["P2", "P3"], fmt=_shares_k)
    axs[0].yaxis.set_major_formatter(FuncFormatter(_shares_k))
    axs[0].set_title("Shares traded on the exchange"); axs[0].set_ylabel("Shares/day (buys + sells)")
    s = primary.groupby(["display_configuration", "policy"])[["opposite_need_volume", "external_gross_volume"]].mean()
    share = (100 * s.opposite_need_volume / s.external_gross_volume).unstack().reindex(CONFIGS)
    _grouped_bars(axs[1], share, ["P2", "P3"], fmt=lambda v: f"{v:.1f}%")
    axs[1].set_title("Share of exchange volume traded against the known need")
    axs[1].set_ylabel("% of exchange volume")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    _finish(fig, name, "Exchange trading volume",
            f"P1 direct routing trades {_shares_k(t['P1'].mean())} shares/day (not drawn); "
            "C3 and C4 forbid trades against the need")


def trade_pattern(iv, seed=1, title_cfg="", name="08_trade_pattern"):
    pols = [p for p in ["P1", "P2", "P3"] if p in set(iv.policy)]
    fig, axs = plt.subplots(len(pols), 1, figsize=(13, 2.3 * len(pols) + 0.8), sharex=True, sharey=True)
    for ax, p in zip(np.atleast_1d(axs), pols):
        z = iv[(iv.seed == seed) & (iv.policy == p)].sort_values("interval")
        ax.bar(z.interval, z.external_trade_x / 1000, width=0.8, color=COLORS[p], zorder=2)
        _zero(ax)
        ax.text(0.005, 0.95, NAMES[p], transform=ax.transAxes, ha="left", va="top",
                fontsize=10.5, fontweight="bold", color=INK)
        ax.set_ylabel("Thousand shares")
    np.atleast_1d(axs)[-1].set_xlabel("Five-minute interval")
    _finish(fig, name, f"Exchange trades through one day{title_cfg} (seed {seed})",
            "Bars above zero are buys, below zero are sells")


def impact_memory(iv, seed=1, title_cfg="", name="09_impact_memory"):
    pols = [p for p in ["P1", "P2", "P3"] if p in set(iv.policy)]
    fig, axs = plt.subplots(len(pols), 1, figsize=(13, 2.3 * len(pols) + 0.8), sharex=True, sharey=True)
    for ax, p in zip(np.atleast_1d(axs), pols):
        z = iv[(iv.seed == seed) & (iv.policy == p)].sort_values("interval")
        ax.bar(z.interval, z.impact_current_state, width=0.8, color=COLORS[p], alpha=0.35, zorder=2,
               label="Current impact G (new trade)")
        ax.plot(z.interval, z.impact_historical_state, color=COLORS[p], lw=2, zorder=3,
                label="Historical impact J (carried over)")
        _zero(ax)
        ax.text(0.005, 0.95, NAMES[p], transform=ax.transAxes, ha="left", va="top",
                fontsize=10.5, fontweight="bold", color=INK)
        ax.set_ylabel("Cents/share")
    ax0 = np.atleast_1d(axs)[0]
    h = [mpl.patches.Patch(color="#9a9a9a", alpha=0.45, label="Current impact G from this interval's trade"),
         mpl.lines.Line2D([], [], color="#5f5f5f", lw=2, label="Historical impact J from the last 5 intervals")]
    lo, hi = ax0.get_ylim()
    ax0.set_ylim(lo, hi + 0.35 * (hi - lo))  # room for the key above the data
    ax0.legend(handles=h, loc="upper right", ncol=2, fontsize=9.5)
    np.atleast_1d(axs)[-1].set_xlabel("Five-minute interval")
    _finish(fig, name, f"Price-impact memory through one day{title_cfg} (seed {seed})",
            "A trade pays the historical impact J it meets; trading against J earns it back")


def impact_by_config(primary, name="10_impact_cost_by_config"):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (m, label) in zip(axs, [("current_impact_cost_dollars", "Current impact"),
                                    ("historical_impact_cost_dollars", "Historical impact (signed)")]):
        for p in ["P1", "P2", "P3"]:
            v = primary[primary.policy == p].groupby("display_configuration")[m].mean().reindex(CONFIGS)
            ax.plot(range(4), v.values, marker="o", ms=7, color=COLORS[p], lw=2)
        _zero(ax); ax.set_title(label)
        ax.set_xticks(range(4), [CONFIG_SHORT[c] for c in CONFIGS]); ax.set_xlim(-0.3, 3.3)
        ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    axs[0].set_ylabel("Mean $/day")
    fig.legend(handles=_legend_handles(["P1", "P2", "P3"]), loc="upper right", ncol=3)
    h3 = primary[primary.policy == "P3"].groupby("display_configuration").historical_impact_cost_dollars.mean()
    sub = "Mean over all days for each configuration"
    if h3.get("C1", 0) < 0 < h3.get("C3", 0):
        sub = (f"Without the speculation ban P3 earns {_dollars(-h3['C1'])}/day from historical impact; "
               f"with it (C3) it pays {_dollars(h3['C3'])}/day")
    _finish(fig, name, "Impact cost across configurations", sub)


# ---------------------------------------------------------------------------
# Per-configuration notebooks
# ---------------------------------------------------------------------------

def _boxes(ax, data, policies):
    bp = ax.boxplot([data[p] for p in policies], widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.6), whiskerprops=dict(color="#8a8a8a"),
                    capprops=dict(color="#8a8a8a"))
    for patch, p in zip(bp["boxes"], policies):
        patch.set_facecolor(mpl.colors.to_rgba(COLORS[p], 0.28)); patch.set_edgecolor(COLORS[p]); patch.set_linewidth(1.5)
    means = [np.mean(data[p]) for p in policies]
    ax.scatter(range(1, len(policies) + 1), means, marker="D", s=34, color="white",
               edgecolor=INK, zorder=4, label="Mean")
    ax.set_xticks(range(1, len(policies) + 1), [p for p in policies])
    return means


def cost_distributions(d, cfg, name="01_cost_distributions"):
    metrics = [("total_execution_cost_dollars", "Total cost"), ("fee_dollars", "Fees"),
               ("current_impact_cost_dollars", "Current impact"),
               ("historical_impact_cost_dollars", "Historical impact (signed)")]
    pols = ["P1", "P2", "P3"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.4))
    for ax, (m, label) in zip(axs, metrics):
        data = {p: d.loc[d.policy == p, m].values for p in pols}
        means = _boxes(ax, data, pols)
        for k, v in enumerate(means, start=1):
            ax.text(k + 0.33, v, _dollars(v), va="center", fontsize=8.5, color=INK)
        ax.set_title(label); ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
        if m.startswith("historical"):
            _zero(ax)
    axs[0].set_ylabel("$/day")
    fig.legend(handles=_legend_handles(pols) + [mpl.lines.Line2D([], [], marker="D", ls="", mfc="white",
               mec=INK, label="Mean")], loc="upper right", ncol=4)
    sub = f"Box = middle 50% of the {d.seed.nunique()} days, line = median, diamond = mean"
    if cfg == "C4":
        sub += "; total uses |x(G+J)|, the signed parts are diagnostics"
    _finish(fig, name, f"{CONFIG_NAMES[cfg]}: daily cost", sub)


def inventory_single(iv, cfg, seed=1, name="02_inventory_path_seed1"):
    fig, ax = plt.subplots(figsize=(13, 4.2))
    _paths_panel(ax, iv, seed, "inventory_end")
    ax.set_ylabel("Inventory (thousand shares)"); ax.set_xlabel("Five-minute interval")
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    _finish(fig, name, f"{CONFIG_NAMES[cfg]}: inventory through one day (seed {seed})",
            "P1 and P2 never hold inventory; only P3 carries a position between intervals")


def inventory_boxes(d, cfg, name="03_inventory_exposure"):
    pols = ["P2", "P3"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (m, label) in zip(axs, [("mean_absolute_inventory", "Mean |inventory|"),
                                    ("peak_absolute_inventory", "Peak |inventory|")]):
        means = _boxes(ax, {p: d.loc[d.policy == p, m].values for p in pols}, pols)
        for k, v in enumerate(means, start=1):
            ax.text(k + 0.33, v, _shares_k(v), va="center", fontsize=9, color=INK)
        ax.set_title(label); ax.yaxis.set_major_formatter(FuncFormatter(_shares_k))
    axs[0].set_ylabel("Shares")
    _finish(fig, name, f"{CONFIG_NAMES[cfg]}: inventory exposure per day",
            "Box = middle 50% of days, diamond = mean")


def mean_impact_profile(iv, cfg, name="06_impact_cost_by_interval"):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, (m, label) in zip(axs, [("current_impact_cost", "Current impact"),
                                    ("historical_impact_cost", "Historical impact (signed)")]):
        g = iv.groupby(["policy", "interval"])[m].mean().reset_index()
        for p in ["P1", "P2", "P3"]:
            z = g[g.policy == p]
            ax.plot(z.interval, z[m], color=COLORS[p], lw=1.8, label=NAMES[p])
        _zero(ax); ax.set_title(label); ax.set_xlabel("Five-minute interval")
        ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    axs[0].set_ylabel("Mean $ per interval")
    axs[1].legend(loc="upper left")
    _finish(fig, name, f"{CONFIG_NAMES[cfg]}: impact cost by time of day",
            f"Mean over {iv.seed.nunique()} days for each five-minute interval")


# ---------------------------------------------------------------------------
# Negative historical impact (analyze_negative_impact.py outputs)
# ---------------------------------------------------------------------------

def negative_impact_decomposition(attr, name="01_historical_impact_decomposition"):
    """Signed historical cost split into paid, earned back through normal timing,
    and earned back through speculation (opposite-need trades plus the
    need-aligned trades made into the impact they created). One row per
    policy for P1/P2 (identical in every configuration), one per P3 config."""
    rows = [("P1", "C1", "P1 (all configs)"), ("P2", "C1", "P2 (all configs)")]
    rows += [("P3", c, f"P3 {CONFIG_NAMES[c]}") for c in CONFIGS]
    a = attr.set_index(["policy", "configuration"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    y = np.arange(len(rows))[::-1]
    for yi, (p, c, label) in zip(y, rows):
        r = a.loc[(p, c)]
        spec = r.opposite_historical_negative + r.aligned_negative_from_opp_memory
        timing = min(0.0, r.historical_negative_gross - spec)
        ax.barh(yi, r.historical_positive_gross, height=0.62, color=COLORS[p], zorder=2)
        ax.barh(yi, timing, height=0.62, color=mpl.colors.to_rgba(COLORS[p], 0.45), zorder=2)
        ax.barh(yi, spec, left=timing, height=0.62, color="white", edgecolor=COLORS[p],
                hatch="////", lw=1.2, zorder=2)
        ax.scatter([r.historical_net], [yi], marker="D", s=46, color="white", edgecolor=INK, zorder=4)
        ax.text(r.historical_positive_gross + 25, yi, f"net {_dollars(r.historical_net)}",
                va="center", fontsize=9.5, color=INK)
    _zero(ax, "x")
    ax.set_yticks(y, [r[2] for r in rows])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.set_xlabel("Historical-impact cost ($/day): right = paid, left = earned back")
    sel = a.loc[[(p, c) for p, c, _ in rows]]
    ax.set_xlim(min(sel.historical_negative_gross.min() * 1.15, -100), sel.historical_positive_gross.max() * 1.3)
    h = [mpl.patches.Patch(color="#7a7a7a", label="Paid (x·J > 0)"),
         mpl.patches.Patch(color=mpl.colors.to_rgba("#7a7a7a", 0.45), label="Earned back: normal timing"),
         mpl.patches.Patch(facecolor="white", edgecolor="#7a7a7a", hatch="////",
                           label="Earned back: speculation"),
         mpl.lines.Line2D([], [], marker="D", ls="", mfc="white", mec=INK, label="Net")]
    ax.legend(handles=h, loc="lower right", fontsize=9.5, frameon=True, facecolor="white", edgecolor="#dddddd")
    c1 = a.loc[("P3", "C1")]
    spec1 = -(c1.opposite_historical_negative + c1.aligned_negative_from_opp_memory)
    _finish(fig, name, "Only P3 earns back more historical impact than it pays",
            f"C1 P3 earns {_dollars(spec1)}/day through speculation: small trades against its need, "
            "then large trades into the price pressure they created")


def negative_impact_examples(ex, name="02_negative_impact_examples"):
    labels = {"A_P3_opposite_need_round_trip": "A. P3 trades against its need",
              "B_P3_aligned_timing": "B. P3 normal timing (need flips)",
              "C_P2_net_flow_flip": "C. P2 net client flow flips"}
    keys = [k for k in labels if k in set(ex.example)]
    fig, axs = plt.subplots(2, len(keys), figsize=(5.0 * len(keys), 6.4), sharex="col")
    axs = np.atleast_2d(axs)
    for j, k in enumerate(keys):
        z = ex[ex.example == k].sort_values("interval")
        p = z.policy.iloc[0]
        top, bot = axs[0, j], axs[1, j]
        top.bar(z.interval, z.external_net_volume / 1000, width=0.7, color=COLORS[p], zorder=2)
        top.plot(z.interval, z.signed_net_need / 1000, color=INK, lw=1.3, ls="--", marker="o", ms=3,
                 label="Known net need X")
        _zero(top)
        top.set_title(labels[k] + f"\nseed {int(z.seed.iloc[0])}", fontsize=11)
        bot.plot(z.interval, z.impact_historical_state, color=COLORS[p], lw=2, marker="o", ms=4)
        _zero(bot)
        for _, r in z.iterrows():
            if abs(r.historical_impact_cost) >= 0.5:
                bot.annotate(_dollars(r.historical_impact_cost), (r.interval, r.impact_historical_state),
                             textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK)
        lo, hi = bot.get_ylim(); bot.set_ylim(lo, hi + 0.25 * (hi - lo))
        bot.set_xlabel("Five-minute interval")
        bot.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        if j == 0:
            top.set_ylabel("Exchange trade x\n(thousand shares)")
            bot.set_ylabel("Historical impact J\n(cents/share)")
            top.legend(loc="best", fontsize=8.5)
    _finish(fig, name, "Three ways a trade meets historical impact from the opposite side",
            "Top: exchange trade (bars) and known net need (dashed). Bottom: J it meets, labelled with x·J/100")


def combined_impact_sign(attr, name="03_combined_impact_sign"):
    """How often x(G+J) is negative, and how much it subtracts, by policy and configuration."""
    rows = [("P2", c) for c in CONFIGS] + [("P3", c) for c in CONFIGS]
    a = attr.set_index(["policy", "configuration"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, (m, label, fmt) in zip(axs, [
            ("intervals_combined_negative", "Intervals per day with x(G+J) < 0", lambda v: f"{v:.1f}"),
            ("combined_negative_gross", "Credit those intervals get under signed cost ($/day)", _dollars)]):
        t = a[m].unstack(0).reindex(CONFIGS)[["P2", "P3"]]
        _grouped_bars(ax, t, ["P2", "P3"], fmt=fmt)
        ax.set_title(label)
        if m == "combined_negative_gross":
            ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    fig.legend(handles=_legend_handles(["P2", "P3"]), loc="upper right", ncol=2)
    _finish(fig, name, "P3 stops creating negative combined impact once it is no longer rewarded",
            "C4 charges these intervals instead of crediting them; P2 cannot change its trades, so its cost rises by twice the credit")
