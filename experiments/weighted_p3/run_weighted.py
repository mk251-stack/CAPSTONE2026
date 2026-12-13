"""Weighted fee/impact objective for P3 (C4): five scenarios on the final-comparison days.

Objective inside every rolling P3 plan (C4 constraints unchanged):

    min  lambda * (Fee - F_U) / (F_N - F_U)  +  (1 - lambda) * (Impact - I_U) / (I_N - I_U)

Fee = c_f * sum|x| and Impact = sum |x (G + J)|, both in dollars. The reference
values come from a payoff table built from the two single-objective anchor runs
(lambda = 0: impact only; lambda = 1: fee only): F_U and I_U are each objective's
best value over the anchors (the utopia point), F_N and I_N its worst (the nadir).
The shifts F_U, I_U do not change the minimiser, so the planner uses the weights

    fee_weight = lambda / (F_N - F_U),   impact_weight = (1 - lambda) / (I_N - I_U),

rescaled so the larger is 1 (a positive rescaling does not change the minimiser).

Stages (run from the repository root):
    python -m experiments.weighted_p3.run_weighted --stage anchors  --days 100 --workers 2
    python -m experiments.weighted_p3.run_weighted --stage weighted --days 100 --workers 2

Same orders as the final comparison: generate_schedule(seed, cv=0.5), seeds 1..days.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.alternative_configs import models
from src.strategies.p1_baseline import generate_schedule

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/tables/weighted_p3"
SCENARIOS = {  # name: lambda = fee weight
    "S1_impact_focused": 0.0,
    "S2_impact_prioritized": 0.25,
    "S3_balanced": 0.5,
    "S4_fee_prioritized": 0.75,
    "S5_fee_focused": 1.0,
}
CV = 0.5


def planner_weights(lam, ref):
    if lam == 0.0:
        return 0.0, 1.0
    if lam == 1.0:
        return 1.0, 0.0
    a = lam / ref["fee_range"]
    b = (1.0 - lam) / ref["impact_range"]
    m = max(a, b)
    return a / m, b / m


def run_day(job):
    name, lam, fw, iw, seed = job
    _, scenario = generate_schedule(seed, CV)
    t0 = time.perf_counter()
    buckets, _ = models.run_p3_variant(scenario, fill="schedule", no_speculation=True,
                                       absolute_impact=True, fee_weight=fw, impact_weight=iw)
    secs = time.perf_counter() - t0
    rows = []
    for b in buckets:
        x = float(b["external_trade_x"])
        rows.append(dict(scenario=name, fee_weight_lambda=lam, seed=seed, interval=int(b["bucket"]),
                         x=x, need=float(b["known_net_need"]), inventory=float(b["desk_inventory_end"]),
                         filled_buy=float(b["filled_buy_shares"]), filled_sell=float(b["filled_sell_shares"]),
                         matched_same_interval=float(b["matched_shares_one_side"]),
                         fee=float(b["fee_dollars"]), impact_abs=float(b["absolute_total_impact_penalty_dollars"]),
                         G=float(b["new_impact"]), J=float(b["old_impact"]),
                         solver_status=b["solver_status"], solve_seconds=float(b["solve_seconds"])))
    return rows, secs


def daily_metrics(iv):
    g = iv.groupby(["scenario", "fee_weight_lambda", "seed"])
    d = g.agg(fee=("fee", "sum"), impact_abs=("impact_abs", "sum"),
              external_shares=("x", lambda s: s.abs().sum()),
              client_shares=("filled_buy", "sum"), client_sell=("filled_sell", "sum"),
              matched_same_interval=("matched_same_interval", "sum"),
              trading_intervals=("x", lambda s: int((s.abs() > 1.0).sum())),
              mean_abs_inventory=("inventory", lambda s: s.abs().mean()),
              peak_abs_inventory=("inventory", lambda s: s.abs().max()),
              final_inventory=("inventory", "last"),
              opposite_need_trades=("x", lambda s: 0)).reset_index()
    d["client_shares"] = d.client_shares + d.client_sell
    d = d.drop(columns="client_sell")
    d["total_cost"] = d.fee + d.impact_abs
    d["internal_matched"] = 0.5 * (d.client_shares - d.external_shares)
    last2 = iv[iv.interval >= iv.interval.max() - 1].groupby(["scenario", "seed"]).x.apply(lambda s: s.abs().sum())
    d = d.merge(last2.rename("last2_shares").reset_index(), on=["scenario", "seed"])
    d["last2_share_of_volume"] = d.last2_shares / d.external_shares
    opp = (iv.x * iv.need < -1e-7).groupby([iv.scenario, iv.seed]).sum().rename("opposite_need_trades")
    d = d.drop(columns="opposite_need_trades").merge(opp.reset_index(), on=["scenario", "seed"])
    return d


def run(names, days, workers, ref):
    jobs = []
    for name in names:
        lam = SCENARIOS[name]
        fw, iw = planner_weights(lam, ref)
        jobs += [(name, lam, fw, iw, s) for s in range(1, days + 1)]
    rows, secs, start = [], [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, (r, s) in enumerate(ex.map(run_day, jobs, chunksize=2), 1):
            rows += r; secs.append(s)
            if i % 25 == 0:
                print(f"{i}/{len(jobs)} days, {time.time() - start:.0f}s", flush=True)
    return pd.DataFrame(rows), time.time() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["anchors", "weighted"], required=True)
    ap.add_argument("--days", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "anchors":
        iv, el = run(["S1_impact_focused", "S5_fee_focused"], args.days, args.workers, None)
        iv.to_csv(OUT / "anchor_intervals.csv", index=False)
        d = daily_metrics(iv)
        m = d.groupby("scenario")[["fee", "impact_abs"]].mean()
        ref = dict(
            fee_utopia=float(m.fee.min()), fee_nadir=float(m.fee.max()),
            impact_utopia=float(m.impact_abs.min()), impact_nadir=float(m.impact_abs.max()),
            fee_utopia_from=m.fee.idxmin(), impact_utopia_from=m.impact_abs.idxmin(),
            days=args.days, cv=CV, elapsed_seconds=round(el, 1))
        ref["fee_range"] = ref["fee_nadir"] - ref["fee_utopia"]
        ref["impact_range"] = ref["impact_nadir"] - ref["impact_utopia"]
        (OUT / "reference_values.json").write_text(json.dumps(ref, indent=2))
        print(json.dumps(ref, indent=2))
    else:
        ref = json.loads((OUT / "reference_values.json").read_text())
        names = ["S2_impact_prioritized", "S3_balanced", "S4_fee_prioritized"]
        iv, el = run(names, args.days, args.workers, ref)
        iv = pd.concat([pd.read_csv(OUT / "anchor_intervals.csv"), iv], ignore_index=True)
        iv = iv.sort_values(["fee_weight_lambda", "seed", "interval"])
        d = daily_metrics(iv)
        # validation
        assert (d.opposite_need_trades == 0).all(), "C4 no-speculation violated"
        assert (d.final_inventory.abs() < 1e-3).all(), "a day did not close flat"
        assert np.allclose(d.total_cost, d.fee + d.impact_abs)
        d["normalized_fee"] = (d.fee - ref["fee_utopia"]) / ref["fee_range"]
        d["normalized_impact"] = (d.impact_abs - ref["impact_utopia"]) / ref["impact_range"]
        d["weighted_objective"] = d.fee_weight_lambda * d.normalized_fee + (1 - d.fee_weight_lambda) * d.normalized_impact
        iv.to_csv(OUT / "interval_results.csv", index=False)
        d.to_csv(OUT / "daily_results.csv", index=False)
        w = {n: dict(zip(("fee_weight", "impact_weight"), planner_weights(l, ref))) for n, l in SCENARIOS.items()}
        (OUT / "manifest.json").write_text(json.dumps(dict(
            scenarios=SCENARIOS, planner_weights=w, reference_values=ref, days=args.days, cv=CV,
            seeds=f"1-{args.days}", constraints="C4: schedule fills, no speculation, |x(G+J)| impact",
            weighted_stage_seconds=round(el, 1)), indent=2))
        print(d.groupby("scenario")[["fee", "impact_abs", "total_cost", "external_shares",
                                     "trading_intervals", "mean_abs_inventory", "last2_share_of_volume"]].mean().round(2))


if __name__ == "__main__":
    main()
