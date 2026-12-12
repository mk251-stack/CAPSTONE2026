"""Final P1 / P2 / P3-C4 comparison under one absolute-value impact convention.

Execution decisions are unchanged:
  P1  src.strategies.p1_baseline.run_p1 (direct routing)
  P2  src.strategies.p2_netting.run_p2 (same-interval netting, zero inventory)
  P3  experiments.alternative_configs.models.run_p3_variant with the finalized C4
      settings (schedule fills, no speculation, |x(G+J)| in the objective)

Only the impact-cost accounting of P1 and P2 changes:
  P1  per trader and interval:  f * (c_f + |alpha*sqrt(f) + s*J_t|)   (s = +1 buy, -1 sell)
  P2  per interval:             c_f*|x_t| + |x_t (G_t + J_t)|
  P3  C4 cost as optimized:     c_f*|x_t| + |x_t (G_t + J_t)|
Each model keeps its own memory recurrence (P1: G = alpha(sqrt(B)-sqrt(S));
P2/P3: G = alpha sgn(x) sqrt(|x|); J = sum_h (6-h)/6 G_{t-h}).

Run from the repository root:
    python -m experiments.final_comparison.run_final_comparison --days 100 --workers 2
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.alternative_configs import models
from src.strategies.p1_baseline import ALPHA, FEE, generate_schedule, run_p1

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/tables/final_comparison"
CASES = {"low": 0.25, "baseline": 0.5, "high": 1.0}


def p1_day(scenario):
    buckets, trades = run_p1(scenario)
    J = {b["bucket"]: float(b["old_impact"]) for b in buckets}
    fee = signed = absolute = 0.0
    for r in trades:
        f = float(r["quantity"])
        s = 1.0 if r["side"] == "buy" else -1.0
        fee += f * FEE / 100
        signed += (f * ALPHA * math.sqrt(f) + s * f * J[r["bucket"]]) / 100
        absolute += f * abs(ALPHA * math.sqrt(f) + s * J[r["bucket"]]) / 100
        # reconcile with the source P1 accounting
        assert math.isclose(r["current_impact_cost_dollars"] + r["old_impact_cost_dollars"],
                            (f * ALPHA * math.sqrt(f) + s * f * J[r["bucket"]]) / 100, rel_tol=1e-9, abs_tol=1e-9)
    gross = sum(float(b["external_buy_shares"]) + float(b["external_sell_shares"]) for b in buckets)
    source_total = sum(float(r["total_cost_dollars"]) for r in trades)
    assert math.isclose(fee + signed, source_total, rel_tol=1e-9)
    return dict(fee=fee, impact_abs=absolute, impact_signed=signed, client_shares=gross,
                external_shares=gross, matched_same_interval=0.0, final_inventory=0.0,
                negative_impact_terms=sum(
                    1 for r in trades
                    if ALPHA * math.sqrt(float(r["quantity"])) + (1 if r["side"] == "buy" else -1) * J[r["bucket"]] < 0))


def netting_like_day(buckets):
    fee = sum(float(b["fee_dollars"]) for b in buckets)
    x = np.array([float(b["external_buy_shares"]) - float(b["external_sell_shares"]) for b in buckets])
    comb = np.array([float(b["new_impact"]) + float(b["old_impact"]) for b in buckets])
    client = sum(float(b.get("filled_buy_shares", b["scheduled_buy_shares"]))
                 + float(b.get("filled_sell_shares", b["scheduled_sell_shares"])) for b in buckets)
    ext = sum(float(b["external_buy_shares"]) + float(b["external_sell_shares"]) for b in buckets)
    return dict(fee=fee, impact_abs=float(np.abs(x * comb).sum() / 100), impact_signed=float((x * comb).sum() / 100),
                client_shares=client, external_shares=ext,
                matched_same_interval=sum(float(b.get("matched_shares_one_side", 0.0)) for b in buckets),
                final_inventory=float(buckets[-1].get("desk_inventory_end", 0.0)),
                peak_abs_inventory=max(abs(float(b.get("desk_inventory_end", 0.0))) for b in buckets),
                mean_abs_inventory=float(np.mean([abs(float(b.get("desk_inventory_end", 0.0))) for b in buckets])),
                negative_impact_terms=int((x * comb < -1e-12).sum()))


def run_day(job):
    case, cv, seed = job
    _, scenario = generate_schedule(seed, cv)
    rows = []
    rows.append(dict(policy="P1", **p1_day(scenario)))
    p2, _ = models.run_p2_netting(scenario, absolute_impact=True)
    rows.append(dict(policy="P2", **netting_like_day(p2)))
    t0 = time.time()
    p3, _ = models.run_p3_variant(scenario, fill="schedule", no_speculation=True, absolute_impact=True)
    r3 = netting_like_day(p3)
    r3["solve_seconds"] = time.time() - t0
    r3["optimizer_total_cost"] = sum(float(b["total_cost_dollars"]) for b in p3)
    r3["solver_statuses"] = ";".join(sorted({str(b["solver_status"]) for b in p3}))
    r3["opposite_need_trades"] = int(sum(bool(b["opposite_need"]) for b in p3))
    r3["min_inventory"] = min(float(b["desk_inventory_end"]) for b in p3)
    rows.append(dict(policy="P3", **r3))
    for r in rows:
        r.update(case=case, cv=cv, seed=seed,
                 total_abs=r["fee"] + r["impact_abs"], total_signed=r["fee"] + r["impact_signed"],
                 internal_matched=0.5 * (r["client_shares"] - r["external_shares"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(c, cv, s) for c, cv in CASES.items() for s in range(1, args.days + 1)]
    start, rows = time.time(), []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(run_day, jobs, chunksize=2), 1):
            rows += r
            if i % 25 == 0:
                print(f"{i}/{len(jobs)} days, {time.time()-start:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    # Validation
    p3 = d[d.policy == "P3"]
    assert np.allclose(p3.total_abs, p3.optimizer_total_cost, rtol=1e-9), "P3 total != C4 optimizer cost"
    assert (p3.opposite_need_trades == 0).all(), "C4 no-speculation violated"
    assert (d.final_inventory.abs() < 1e-3).all(), "a day did not close flat"
    assert (d[d.policy == "P2"].peak_abs_inventory < 1e-9).all(), "P2 held inventory"
    assert (d[["fee", "impact_abs", "total_abs"]] >= 0).all().all()
    assert np.allclose(d.total_abs, d.fee + d.impact_abs)
    d.to_csv(OUT / "daily_results.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        days=args.days, cases=CASES, seeds=f"1-{args.days}", fee_cents_per_share=FEE, alpha=ALPHA,
        memory_weights="(6-h)/6, h=1..5", elapsed_seconds=round(time.time() - start, 1),
        p3="models.run_p3_variant(fill='schedule', no_speculation=True, absolute_impact=True) = C4"), indent=2))
    print(d.groupby(["case", "policy"])[["fee", "impact_abs", "total_abs", "impact_signed", "total_signed"]].mean().round(1))


if __name__ == "__main__":
    main()
