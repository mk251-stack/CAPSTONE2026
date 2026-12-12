"""Why can historical-impact cost be negative, and why mostly for P3?

Run after ``postprocess_validate.py`` from the repository root:

    python -m experiments.alternative_configs.analyze_negative_impact

Outputs (results/tables/alternative_configs/):
  negative_impact_attribution.csv        configuration x policy means per day
  negative_impact_attribution_daily.csv  the same per seed
  negative_impact_examples.csv           short interval windows used as examples
  memory_definition_check.csv            impact-memory consistency checks

All numbers are realized interval accounting. They describe what the policies
did; they do not prove the optimizer's intent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/tables/alternative_configs"
W = np.array([5, 4, 3, 2, 1]) / 6.0
ALPHA = 0.02
EPS = 1e-8


def lagged(g):
    """J_t = sum_h w_h G_{t-h} for one day's G path."""
    out = np.zeros_like(g)
    for h, w in enumerate(W, start=1):
        out[h:] += w * g[:-h]
    return out


def day_rows(frame):
    f = frame.sort_values("interval")
    x = f.external_net_volume.to_numpy(float)
    need = f.signed_net_need.to_numpy(float)
    J = f.impact_historical_state.to_numpy(float)
    G = f.impact_current_state.to_numpy(float)
    hist = f.historical_impact_cost.to_numpy(float)
    fee = f.fee_cost.to_numpy(float)
    cur = f.current_impact_cost.to_numpy(float)
    combined = x * (G + J) / 100
    opposite = x * need < -EPS
    against_j = x * J < -EPS
    gross = np.abs(x).sum()

    # Split J into the part created by earlier opposite-need trades and the
    # part created by earlier need-aligned trades (G from each class, decayed).
    g_opp = np.where(opposite, G, 0.0)
    J_from_opp = lagged(g_opp)
    J_from_aligned = J - J_from_opp
    aligned = ~opposite
    neg = hist < 0
    # historical cost of aligned trades, split by the source of J
    hist_aligned_from_opp = x * J_from_opp / 100
    hist_aligned_from_aln = x * J_from_aligned / 100

    # Round trips: an opposite-need trade followed within 5 intervals by an
    # external trade in the other direction.
    reversed_count = 0
    idx = np.flatnonzero(opposite)
    for i in idx:
        later = x[i + 1:i + 6]
        if np.any(later * x[i] < -EPS):
            reversed_count += 1
    return dict(
        external_gross_volume=gross,
        intervals_traded=int((np.abs(x) > EPS).sum()),
        intervals_against_J=int(against_j.sum()),
        volume_against_J=float(np.abs(x[against_j]).sum()),
        pct_volume_against_J=100 * float(np.abs(x[against_j]).sum()) / gross if gross else 0.0,
        historical_net=float(hist.sum()),
        historical_negative_gross=float(hist[neg].sum()),
        historical_positive_gross=float(hist[~neg].sum()),
        opposite_need_volume=float(np.abs(x[opposite]).sum()),
        pct_volume_opposite_need=100 * float(np.abs(x[opposite]).sum()) / gross if gross else 0.0,
        opposite_need_intervals=int(opposite.sum()),
        opposite_historical_net=float(hist[opposite].sum()),
        opposite_historical_negative=float(hist[opposite & neg].sum()),
        aligned_historical_net=float(hist[aligned].sum()),
        aligned_historical_negative=float(hist[aligned & neg].sum()),
        aligned_negative_from_opp_memory=float(hist_aligned_from_opp[aligned & neg].sum()),
        aligned_negative_from_aligned_memory=float(hist_aligned_from_aln[aligned & neg].sum()),
        opposite_reversed_within_5=reversed_count,
        opposite_mean_trade_size=float(np.abs(x[opposite]).mean()) if opposite.any() else 0.0,
        aligned_mean_trade_size=float(np.abs(x[aligned & (np.abs(x) > EPS)]).mean()) if (aligned & (np.abs(x) > EPS)).any() else 0.0,
        opposite_fee_and_current_cost=float((fee + cur)[opposite].sum()),
        # what the opposite-need trades buy: historical impact earned by all
        # trades on the J those trades created, net of what they pay themselves
        hist_on_opp_memory_all_trades=float((x * J_from_opp / 100).sum()),
        current_impact=float(f.current_impact_cost.sum()),
        signed_combined_impact=float(combined.sum()),
        combined_negative_gross=float(combined[combined < 0].sum()),
        intervals_combined_negative=int((combined < -1e-12).sum()),
        absolute_combined_impact=float(np.abs(combined).sum()),
        total_cost=float(f.total_execution_cost.sum()),
    )


def main():
    iv = pd.read_csv(DATA / "interval_results.csv", low_memory=False)
    iv = iv[iv.configuration.isin(["C1", "C2", "C3", "C4", "C1_arrival_ref"])]
    rows = []
    for (cfg, pol, seed), f in iv.groupby(["configuration", "policy", "seed"], sort=True):
        rows.append(dict(configuration=cfg, policy=pol, seed=int(seed), **day_rows(f)))
    daily = pd.DataFrame(rows)
    daily.to_csv(DATA / "negative_impact_attribution_daily.csv", index=False)
    summary = daily.drop(columns="seed").groupby(["configuration", "policy"]).mean().reset_index()
    summary["opposite_share_of_negative_historical_pct"] = (
        100 * summary.opposite_historical_negative / summary.historical_negative_gross.replace(0, np.nan))
    summary["aligned_share_of_negative_historical_pct"] = (
        100 * summary.aligned_historical_negative / summary.historical_negative_gross.replace(0, np.nan))
    summary["opposite_reversed_within_5_pct"] = (
        100 * summary.opposite_reversed_within_5 / summary.opposite_need_intervals.replace(0, np.nan))
    summary.to_csv(DATA / "negative_impact_attribution.csv", index=False)

    # --- impact-memory consistency ------------------------------------------
    checks = []
    for (cfg, pol), f in iv.groupby(["configuration", "policy"]):
        err_j, err_h = 0.0, 0.0
        for _, d in f.groupby("seed"):
            d = d.sort_values("interval")
            G = d.impact_current_state.to_numpy(float)
            err_j = max(err_j, float(np.max(np.abs(lagged(G) - d.impact_historical_state.to_numpy(float)))))
            err_h = max(err_h, float(np.max(np.abs(
                d.external_net_volume.to_numpy(float) * d.impact_historical_state.to_numpy(float) / 100
                - d.historical_impact_cost.to_numpy(float)))))
        checks.append(dict(configuration=cfg, policy=pol,
                           max_error_J_equals_weighted_lagged_G=err_j,
                           max_error_historical_cost_equals_xJ_over_100=err_h))
    # P1 records G = alpha (sqrt(B) - sqrt(S)); P2/P3 record G = alpha sgn(x) sqrt(|x|).
    p1 = iv[(iv.configuration == "C1") & (iv.policy == "P1")]
    expected_p1 = ALPHA * (np.sqrt(p1.external_buy_volume) - np.sqrt(p1.external_sell_volume))
    p23 = iv[iv.policy.isin(["P2", "P3"])]
    x = p23.external_net_volume.to_numpy(float)
    expected_p23 = ALPHA * np.sign(x) * np.sqrt(np.abs(x))
    checks.append(dict(configuration="all", policy="P1",
                       note="G_t = alpha*(sqrt(B_t) - sqrt(S_t))",
                       max_error_G_definition=float(np.max(np.abs(expected_p1 - p1.impact_current_state)))))
    checks.append(dict(configuration="all", policy="P2,P3",
                       note="G_t = alpha*sgn(x_t)*sqrt(|x_t|)",
                       max_error_G_definition=float(np.max(np.abs(expected_p23 - p23.impact_current_state)))))
    # Counterfactual: P1's historical cost if its memory used net-flow G (as P2/P3 do).
    cf = []
    for seed, d in p1.groupby("seed"):
        d = d.sort_values("interval")
        net = d.external_net_volume.to_numpy(float)
        g_net = ALPHA * np.sign(net) * np.sqrt(np.abs(net))
        cf.append(dict(seed=seed, p1_historical_actual=float(d.historical_impact_cost.sum()),
                       p1_historical_with_net_memory=float((net * lagged(g_net) / 100).sum()),
                       p1_mean_abs_G=float(np.abs(d.impact_current_state).mean()),
                       net_memory_mean_abs_G=float(np.abs(g_net).mean())))
    cf = pd.DataFrame(cf)
    checks.append(dict(configuration="C1", policy="P1",
                       note="P1 historical cost: actual memory vs net-flow memory (mean $/day)",
                       p1_historical_actual=cf.p1_historical_actual.mean(),
                       p1_historical_with_net_memory=cf.p1_historical_with_net_memory.mean(),
                       p1_mean_abs_G=cf.p1_mean_abs_G.mean(),
                       net_memory_mean_abs_G=cf.net_memory_mean_abs_G.mean()))
    pd.DataFrame(checks).to_csv(DATA / "memory_definition_check.csv", index=False)

    # --- representative examples ------------------------------------------
    cols = ["configuration", "policy", "seed", "interval", "signed_net_need", "external_net_volume",
            "inventory_end", "impact_current_state", "impact_historical_state",
            "current_impact_cost", "historical_impact_cost"]
    ex = []
    c1p3 = iv[(iv.configuration == "C1") & (iv.policy == "P3")].copy()
    c1p3["opp"] = c1p3.external_net_volume * c1p3.signed_net_need < -EPS
    # (a) largest negative historical cost on an opposite-need interval
    a = c1p3[c1p3.opp].nsmallest(1, "historical_impact_cost").iloc[0]
    # (b) largest negative historical cost on a need-aligned interval whose J
    #     came only from aligned trades in the previous five intervals
    c1p3 = c1p3.sort_values(["seed", "interval"])
    prev_opp = (c1p3.groupby("seed").opp.transform(
        lambda s: s.shift(1, fill_value=False).astype(int).rolling(5, min_periods=1).sum()) > 0)
    b = c1p3[(~c1p3.opp) & (~prev_opp) & (c1p3.historical_impact_cost < 0) & c1p3.interval.between(6, 76)].nsmallest(1, "historical_impact_cost").iloc[0]
    # (c) a typical P2 interval with negative historical cost (net flow flipped)
    p2 = iv[(iv.configuration == "C1") & (iv.policy == "P2")]
    p2neg = p2[p2.historical_impact_cost < 0]
    c = p2neg.iloc[(p2neg.historical_impact_cost - p2neg.historical_impact_cost.median()).abs().argsort().iloc[0]]
    for label, row, frame in [("A_P3_opposite_need_round_trip", a, c1p3),
                              ("B_P3_aligned_timing", b, c1p3),
                              ("C_P2_net_flow_flip", c, p2)]:
        win = frame[(frame.seed == row.seed) & frame.interval.between(row.interval - 4, row.interval + 2)][cols].copy()
        win.insert(0, "example", label)
        ex.append(win)
    pd.concat(ex).to_csv(DATA / "negative_impact_examples.csv", index=False)

    pd.set_option("display.width", 220)
    show = ["configuration", "policy", "historical_net", "historical_negative_gross", "historical_positive_gross",
            "pct_volume_against_J", "pct_volume_opposite_need", "opposite_share_of_negative_historical_pct",
            "aligned_negative_from_opp_memory", "aligned_negative_from_aligned_memory",
            "opposite_reversed_within_5_pct", "combined_negative_gross", "intervals_combined_negative"]
    print(summary[show].round(2).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
    print(pd.concat(ex).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
