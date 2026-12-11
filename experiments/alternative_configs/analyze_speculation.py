"""Attribute signed historical-impact costs to need-aligned and opposite-need P3 trades.

This is a descriptive accounting and sequence diagnostic, not a causal proof of
the optimizer's intent. Run after `postprocess_validate.py` from the repository
root with `python -m experiments.alternative_configs.analyze_speculation`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/tables/alternative_configs"
iv = pd.read_csv(DATA / "interval_results.csv", low_memory=False)
iv = iv[(iv.policy == "P3") & iv.configuration.isin(
    ["C1", "C1_schedule", "C2", "C3", "C4"]
)].copy()
iv = iv.sort_values(["configuration", "seed", "interval"])
iv["opposite_need"] = iv.opposite_need_shares > 1e-7
iv["against_historical_state"] = (
    iv.external_net_volume * iv.impact_historical_state < -1e-8
)

daily_rows = []
for (configuration, seed), frame in iv.groupby(["configuration", "seed"], sort=True):
    opposite = frame.opposite_need
    favorable = frame.against_historical_state
    historical = frame.historical_impact_cost
    opposite_rows = frame[opposite]
    reversal_count = reversal_aligned_count = 0
    reversal_source_volume = reversal_source_hist = 0.0
    for _, row in opposite_rows.iterrows():
        later = frame[
            (frame.interval > row.interval)
            & (frame.interval <= row.interval + 5)
            & (frame.external_net_volume * row.external_net_volume < -1e-8)
        ]
        if later.empty:
            continue
        reversal = later.iloc[0]
        reversal_count += 1
        reversal_source_volume += float(row.external_gross_volume)
        reversal_source_hist += float(row.historical_impact_cost)
        if float(reversal.external_net_volume * reversal.signed_net_need) > 1e-8:
            reversal_aligned_count += 1
    daily_rows.append(dict(
        configuration=configuration,
        seed=int(seed),
        external_gross_volume=float(frame.external_gross_volume.sum()),
        opposite_need_volume=float(frame.opposite_need_shares.sum()),
        opposite_need_volume_pct=(
            100 * float(frame.opposite_need_shares.sum()) / float(frame.external_gross_volume.sum())
            if float(frame.external_gross_volume.sum()) else 0.0
        ),
        opposite_need_intervals=int(opposite.sum()),
        historical_impact_net=float(historical.sum()),
        historical_impact_negative_gross=float(historical.clip(upper=0).sum()),
        historical_impact_positive_gross=float(historical.clip(lower=0).sum()),
        opposite_historical_net=float(historical[opposite].sum()),
        opposite_historical_negative_gross=float(historical[opposite].clip(upper=0).sum()),
        opposite_historical_positive_gross=float(historical[opposite].clip(lower=0).sum()),
        aligned_historical_net=float(historical[~opposite].sum()),
        aligned_historical_negative_gross=float(historical[~opposite].clip(upper=0).sum()),
        aligned_historical_positive_gross=float(historical[~opposite].clip(lower=0).sum()),
        opposite_volume_against_historical=float(frame.loc[opposite & favorable, "external_gross_volume"].sum()),
        aligned_volume_against_historical=float(frame.loc[~opposite & favorable, "external_gross_volume"].sum()),
        opposite_trades_reversed_within_5=int(reversal_count),
        reversed_trade_source_volume=float(reversal_source_volume),
        reversed_trade_source_historical_net=float(reversal_source_hist),
        reversed_trade_updated_need_aligned=int(reversal_aligned_count),
    ))

daily = pd.DataFrame(daily_rows)
daily.to_csv(DATA / "speculation_impact_attribution_daily.csv", index=False)

summary = daily.groupby("configuration").mean(numeric_only=True).reset_index()
summary["opposite_share_of_gross_negative_historical_pct"] = (
    100 * summary.opposite_historical_negative_gross.abs()
    / summary.historical_impact_negative_gross.abs().replace(0, np.nan)
)
summary["opposite_share_of_external_volume_pct_ratio_of_means"] = (
    100 * summary.opposite_need_volume / summary.external_gross_volume.replace(0, np.nan)
)
summary["reversed_within_5_share_pct"] = (
    100 * summary.opposite_trades_reversed_within_5
    / summary.opposite_need_intervals.replace(0, np.nan)
)
summary["updated_need_aligned_reversal_share_pct"] = (
    100 * summary.reversed_trade_updated_need_aligned
    / summary.opposite_trades_reversed_within_5.replace(0, np.nan)
)
summary.to_csv(DATA / "speculation_impact_attribution.csv", index=False)
daily_costs = pd.read_csv(DATA / "daily_metrics.csv")
mean_cost = lambda cfg: float(daily_costs.loc[
    daily_costs.configuration.eq(cfg) & daily_costs.policy.eq("P3"),
    "total_execution_cost_dollars"
].mean())
mean_metric = lambda cfg, pol, col: float(daily_costs.loc[
    daily_costs.configuration.eq(cfg) & daily_costs.policy.eq(pol), col
].mean())

def mean(cfg, col):
    return float(summary.loc[summary.configuration.eq(cfg), col].iloc[0])

def money(v):
    return f"${v:,.2f}"

report = [
    "# P3 opposite-need and historical-impact audit",
    "",
    "## Definitions and limits",
    "",
    "At each interval, the signed known net need is outstanding known buys minus outstanding known sells minus current desk inventory after that interval's customer fills. A trade is flagged as **opposite-need** when its signed external trade `x_t` has the opposite sign. This is a useful risk flag: it increases the external position required to flatten against the currently known book. It does not prove the trade is inappropriate; later order arrivals, inventory management, and execution timing can change its interpretation.",
    "",
    "A negative historical-impact cost is counted directly where `x_t * J_t < 0`. The amounts below are realized interval accounting, not a causal decomposition of why a nonconvex optimizer selected a plan. Restricting trade signs changes the entire re-optimized path, so the C3-minus-C1 difference is not equal to the negative historical cost sitting in opposite-need intervals.",
    "",
    "## C1 schedule-fill P3: direct attribution",
    "",
    f"Across 100 days, P3 averages {mean('C1_schedule','external_gross_volume'):,.0f} shares of external gross volume and {mean('C1_schedule','opposite_need_volume'):,.0f} opposite-need shares per day ({mean('C1_schedule','opposite_share_of_external_volume_pct_ratio_of_means'):.1f}% as the ratio of mean volumes; the mean of daily percentages is reported separately in `daily_metrics.csv`). The mean signed historical-impact cost is {money(mean('C1_schedule','historical_impact_net'))}/day.",
    "",
    f"Against P1 in C1, schedule-fill P3 lowers mean daily total cost by {money(mean_metric('C1','P1','total_execution_cost_dollars')-mean_metric('C1_schedule','P3','total_execution_cost_dollars'))}. The accounting breakdown is {money(mean_metric('C1','P1','fee_dollars')-mean_metric('C1_schedule','P3','fee_dollars'))} lower fees, {money(mean_metric('C1','P1','current_impact_cost_dollars')-mean_metric('C1_schedule','P3','current_impact_cost_dollars'))} lower current impact, and {money(mean_metric('C1','P1','historical_impact_cost_dollars')-mean_metric('C1_schedule','P3','historical_impact_cost_dollars'))} lower signed historical impact. This is a cost-component decomposition, not a causal attribution to a particular trade class.",
    "",
    f"Opposite-need intervals contribute {money(mean('C1_schedule','opposite_historical_negative_gross'))}/day in gross negative historical-impact cost and {money(mean('C1_schedule','opposite_historical_positive_gross'))}/day in positive contributions, for a net {money(mean('C1_schedule','opposite_historical_net'))}/day. Their gross negative contribution is {mean('C1_schedule','opposite_share_of_gross_negative_historical_pct'):.1f}% of all gross negative historical-impact cost. Need-aligned intervals account for the remaining {money(mean('C1_schedule','aligned_historical_net'))}/day net historical-impact reduction.",
    "",
    f"Among the flagged opposite-need trades, {mean('C1_schedule','opposite_volume_against_historical'):,.0f} shares/day also trade against the signed historical state (`x_t * J_t < 0`). This is the subset with a direct favorable historical-cost sign; it is still not proof that historical impact was the optimizer's primary motive.",
    "",
    f"A short-horizon sequence diagnostic finds {mean('C1_schedule','opposite_trades_reversed_within_5'):.1f} opposite-need trade intervals per day followed by an opposite-signed external trade within five buckets. In {mean('C1_schedule','updated_need_aligned_reversal_share_pct'):.1f}% of those sequences, the reversal trade aligns with the updated known net need. The original counter-need trade averages {mean('C1_schedule','reversed_trade_source_volume'):,.0f} shares/day across these sequences. This identifies candidate short-lived round trips but does not match equal quantities or establish intent; new order flow can also change the need.",
    "",
    "## Reference and constrained comparisons",
    "",
    f"The exact C1 arrival-fill P3 reference has {money(mean('C1','historical_impact_net'))}/day signed historical impact, with {money(mean('C1','opposite_historical_negative_gross'))}/day gross negative impact in opposite-need intervals ({mean('C1','opposite_share_of_gross_negative_historical_pct'):.1f}% of its gross negative historical-impact total). Its pattern is similar to the schedule-fill companion.",
    "",
    f"C3 prohibits opposite-need trades but preserves execution timing and impact memory. It still records {mean('C3','aligned_volume_against_historical'):,.0f} shares/day of need-aligned external trades against the historical state, while net historical-impact cost is {money(mean('C3','historical_impact_net'))}/day. The optimizer can still time need-aligned trades around impact memory, though the positive net historical cost shows that favorable intervals do not outweigh the unfavorable ones in aggregate.",
    "",
    f"Relative to C1 schedule-fill P3, C3 raises mean total cost by {money(mean_cost('C3')-mean_cost('C1_schedule'))}/day (paired estimate is in `paired_differences.csv`) and raises net historical-impact cost by {money(mean('C3','historical_impact_net')-mean('C1_schedule','historical_impact_net'))}/day. The latter is far larger than the {money(abs(mean('C1_schedule','opposite_historical_net')))}/day net cost observed directly in opposite-need intervals because the sign restriction re-optimizes many need-aligned trades too. The effect is therefore not attributable solely to those flagged intervals.",
    "",
    "## Files and interpretation",
    "",
    "`speculation_impact_attribution.csv` contains cross-day means by configuration; `speculation_impact_attribution_daily.csv` contains the per-seed values. The main `interval_results.csv` remains the source for interval-by-interval review. Treat opposite-need volume as a diagnostic category, not a verdict. The most defensible interpretation is that the baseline P3 uses both favorable timing of need-aligned trades and a smaller set of counter-need trades; the direct historical-cost accounting attributes only a small share of its gross negative historical contribution to the latter.",
    "",
]
out = ROOT / "docs/alternative_configs/speculation_impact_audit.md"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(report), encoding="utf-8")
print(f"Wrote {DATA/'speculation_impact_attribution.csv'}")
print(f"Wrote {out}")
