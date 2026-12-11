"""Run the four alternative-model experiments on common random-number days.

From the repository root:
  python -m experiments.alternative_configs.run_experiment --days 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from experiments.alternative_configs import models
from experiments.p1_experiments import fingerprint
from src.strategies.p1_baseline import generate_schedule, run_p1
from src.strategies.p2_netting import run_p2 as run_p2_source
from src.strategies.p3_optimization import run_p3

FEE, ALPHA, WEIGHTS, N_INTERVALS = models.FEE, models.ALPHA, models.WEIGHTS, models.N_INTERVALS

OUT = Path("results/tables/alternative_configs")
NAMES = {
    "C1": "Configuration 1: signed inventory, equal-split P2 heuristic",
    "C1_schedule": "Configuration 1 comparison: schedule-fill P3",
    "C2": "Configuration 2: nonnegative inventory for P2 and P3",
    "C3": "Configuration 3: no speculation for P2 and P3",
    "C4": "Configuration 4: shared no-speculation + absolute impact",
}


def _need_path(scenario, buckets, fill):
    """Reconstruct P3's signed known net need before each external decision."""
    from src.strategies.p3_optimization import original_orders
    from collections import defaultdict
    from decimal import Decimal
    from src.simulation import OrderSide
    orders = original_orders(scenario)
    arrivals = defaultdict(list)
    for order in orders:
        arrivals[order.arrival].append(order)
    known, remaining = {}, {}
    inventory, needs = 0.0, []
    for t, row in enumerate(buckets):
        for order in arrivals.get(t, ()):
            known[order.order_id] = order
            remaining[order.order_id] = order.quantity
        due = {}
        for oid, left in remaining.items():
            if left <= 0:
                continue
            order = known[oid]
            q = left if fill == "arrival" else min(left, order.pieces.get(t, Decimal(0)))
            if t == order.deadline:
                q = left
            if q > 0:
                due[oid] = q
        buy = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.BUY)
        sell = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.SELL)
        inventory += sell - buy
        for oid, q in due.items():
            remaining[oid] -= q
        outstanding = math.fsum(float(q) if known[oid].side is OrderSide.BUY else -float(q)
                                for oid, q in remaining.items())
        needs.append(outstanding - inventory)
        inventory += row["external_buy_shares"] - row["external_sell_shares"]
    return needs


def normalize_buckets(policy, configuration, scenario, buckets, fill=None):
    """Attach a consistent set of interval diagnostics for every policy."""
    rows = []
    if policy == "P3":
        needs = [r.get("known_net_need") for r in buckets]
        if any(v is None for v in needs):
            needs = _need_path(scenario, buckets, fill or "schedule")
    else:
        needs = []
    inventory = 0.0
    for i, raw in enumerate(buckets):
        r = dict(raw)
        slot = scenario.orders_by_interval[i]
        sched_buy = math.fsum(float(o.quantity) for o in slot if o.side.value == "buy")
        sched_sell = math.fsum(float(o.quantity) for o in slot if o.side.value == "sell")
        r.setdefault("scheduled_buy_shares", sched_buy)
        r.setdefault("scheduled_sell_shares", sched_sell)
        filled_buy = float(r.get("filled_buy_shares", sched_buy))
        filled_sell = float(r.get("filled_sell_shares", sched_sell))
        x = float(r.get("external_buy_shares", 0.0)) - float(r.get("external_sell_shares", 0.0))
        inv_end = float(r.get("desk_inventory_end", 0.0))
        inv_start = float(r.get("desk_inventory_start", inventory))
        if policy == "P1":
            need = float(r.get("scheduled_buy_shares", 0.0)) - float(r.get("scheduled_sell_shares", 0.0))
        elif policy == "P2":
            # The experimental carry variant records the known net need after
            # current customer fills. Legacy source-P2 rows have no such field.
            need = float(r.get("known_net_need",
                float(r.get("scheduled_buy_shares", 0.0))
                - float(r.get("scheduled_sell_shares", 0.0)) - inv_start))
        else:
            need = float(needs[i])
        spec = abs(x) if x * need < -1e-8 else 0.0
        current = float(r.get("current_impact_cost_dollars", 0.0))
        historical = float(r.get("old_impact_cost_dollars", 0.0))
        signed_impact = float(r.get("signed_impact_cost_dollars", current + historical))
        abs_penalty = float(r.get("absolute_total_impact_penalty_dollars", abs(signed_impact)))
        fee = float(r.get("fee_dollars", 0.0))
        total = float(r.get("total_cost_dollars", fee + signed_impact))
        scheduled = float(r["scheduled_buy_shares"]) + float(r["scheduled_sell_shares"])
        filled = float(r.get("filled_buy_shares", r.get("scheduled_buy_shares", 0.0))) + float(r.get("filled_sell_shares", r.get("scheduled_sell_shares", 0.0)))
        row = dict(r)
        row.update(configuration=configuration, policy=policy, interval=i+1,
            external_trade_x=x, signed_net_need=need, opposite_need_shares=spec,
            opposite_need_interval=bool(spec > 0), inventory_start=inv_start,
            inventory_end=inv_end, impact_current_state=float(r.get("new_impact", 0.0)),
            impact_historical_state=float(r.get("old_impact", 0.0)),
            current_impact_cost=current, historical_impact_cost=historical,
            signed_total_impact_cost=signed_impact,
            absolute_total_impact_penalty=abs_penalty, fee_cost=fee,
            total_execution_cost=total, scheduled_shares=scheduled,
            filled_shares=filled, filled_buy_shares=filled_buy, filled_sell_shares=filled_sell,
            inventory_after_order_fills=float(r.get("inventory_after_order_fills",inv_start+filled_sell-filled_buy)),
            unfilled_shares=max(0.0, scheduled-filled),
            external_buy_volume=float(r.get("external_buy_shares", 0.0)),
            external_sell_volume=float(r.get("external_sell_shares", 0.0)),
            external_gross_volume=float(r.get("external_buy_shares", 0.0))+float(r.get("external_sell_shares", 0.0)),
            external_net_volume=x, internal_match_volume_one_side=float(r.get("matched_shares_one_side", 0.0)))
        rows.append(row)
        inventory = inv_end
    return rows


def daily_metrics(configuration, policy, seed, sha, scenario, rows):
    d = pd.DataFrame(rows)
    inv = d.inventory_end.to_numpy(float)
    costs = d.total_execution_cost.to_numpy(float)
    scheduled = float(d.scheduled_shares.sum())
    filled = float(d.filled_shares.sum())
    buys, sells = float(d.external_buy_volume.sum()), float(d.external_sell_volume.sum())
    return dict(configuration=configuration, configuration_name=NAMES[configuration], policy=policy,
        seed=seed, scenario_sha256=sha, fee_dollars=float(d.fee_cost.sum()),
        current_impact_cost_dollars=float(d.current_impact_cost.sum()),
        historical_impact_cost_dollars=float(d.historical_impact_cost.sum()),
        signed_total_impact_cost_dollars=float(d.signed_total_impact_cost.sum()),
        absolute_total_impact_penalty_dollars=float(d.absolute_total_impact_penalty.sum()),
        total_execution_cost_dollars=float(d.total_execution_cost.sum()),
        daily_cost_sd_bucket=float(np.std(costs, ddof=1)) if len(costs)>1 else 0.0,
        mean_inventory=float(inv.mean()), mean_absolute_inventory=float(np.abs(inv).mean()),
        peak_absolute_inventory=float(np.abs(inv).max()), minimum_inventory=float(inv.min()),
        maximum_inventory=float(inv.max()), terminal_inventory=float(inv[-1]),
        negative_inventory_intervals=int((inv < -1e-6).sum()),
        positive_inventory_intervals=int((inv > 1e-6).sum()),
        external_buy_volume=buys, external_sell_volume=sells,
        external_gross_volume=buys+sells, external_net_volume=buys-sells,
        intervals_with_external_trading=int((d.external_gross_volume > 1e-8).sum()),
        opposite_need_trade_intervals=int(d.opposite_need_interval.sum()),
        opposite_need_volume=float(d.opposite_need_shares.sum()),
        opposite_need_pct_external_volume=100*float(d.opposite_need_shares.sum())/(buys+sells) if buys+sells else 0.0,
        order_fulfillment_rate=filled/scheduled if scheduled else 1.0,
        unfulfilled_quantity=max(0.0, scheduled-filled),
        internal_matching_volume_one_side=float(d.internal_match_volume_one_side.sum()),
        mean_external_trade_volume=float(d.external_gross_volume.mean()),
        solver_status_counts=json.dumps(d.solver_status.value_counts().to_dict()) if "solver_status" in d else "{}",
        solver_seconds=float(d.solve_seconds.sum()) if "solve_seconds" in d else 0.0,
        solver_iterations=int(d.solver_iterations.sum()) if "solver_iterations" in d else 0)


def run_one_seed(task):
    """Run all requested policies on one shared input day (process-pool safe)."""
    seed, price = task
    daily, interval = [], []
    originals, scenario = generate_schedule(seed, 0.5)
    sha = fingerprint(originals)
    policies = []
    # P1 remains the source implementation. Experimental P2 carries inventory
    # by spreading the currently known signed need evenly over remaining slots.
    b, _ = run_p1(scenario, price)
    policies.append(("C1", "P1", b, None))
    b, _ = models.run_p2_carry_heuristic(scenario, price)
    policies.append(("C1", "P2", b, "schedule"))
    # Preserve the exact arrival-fill P3 reference and a schedule-fill P3
    # companion; the latter is the primary P2/P3 comparison for C1.
    b, _ = run_p3(scenario, price, fill="arrival")
    policies.append(("C1", "P3", b, "arrival"))
    # Schedule-fill P3 is a harmonized companion for cross-configuration comparisons.
    b, _ = run_p3(scenario, price, fill="schedule")
    policies.append(("C1_schedule", "P3", b, "schedule"))
    # C2 changes only the shared inventory lower bound for P2/P3.
    b, _ = models.run_p2_carry_heuristic(scenario, price, nonnegative_inventory=True)
    policies.append(("C2", "P2", b, "schedule"))
    b, _ = models.run_p3_variant(scenario, fill="schedule", nonnegative_inventory=True)
    policies.append(("C2", "P3", b, "schedule"))
    b, _ = run_p1(scenario, price)
    policies.append(("C2", "P1", b, None))
    # The P2 sign rule is redundant: equal-split execution always has the
    # current known-need sign while retaining the P2 timing heuristic.
    b, _ = models.run_p2_carry_heuristic(scenario, price, no_speculation=True)
    policies.append(("C3", "P2", b, "schedule"))
    b, _ = models.run_p3_variant(scenario, fill="schedule", no_speculation=True)
    policies.append(("C3", "P3", b, "schedule"))
    b, _ = run_p1(scenario, price)
    policies.append(("C3", "P1", b, None))
    # C4 scores P2 with the absolute objective; its heuristic decisions do not
    # change because P2 does not optimize impact cost.
    b, _ = models.run_p2_carry_heuristic(scenario, price, no_speculation=True,
                                         absolute_impact=True)
    policies.append(("C4", "P2", b, "schedule"))
    b, _ = models.run_p3_variant(scenario, fill="schedule", no_speculation=True, absolute_impact=True)
    policies.append(("C4", "P3", b, "schedule"))
    b, _ = run_p1(scenario, price)
    policies.append(("C4", "P1", b, None))
    for config, policy, buckets, fill in policies:
        rows = normalize_buckets(policy, config, scenario, buckets, fill)
        daily.append(daily_metrics(config, policy, seed, sha, scenario, rows))
        interval.extend(dict(seed=seed, scenario_sha256=sha, **r) for r in rows)
    return seed, sha, daily, interval


def make_runs(days=100, first_seed=1, price=100.0, workers=1, checkpoint_dir=None):
    from concurrent.futures import ProcessPoolExecutor
    daily, interval, scenarios_sha = [], [], {}
    started = time.perf_counter()
    tasks = [(seed, price) for seed in range(first_seed, first_seed+days)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for completed, result in enumerate(pool.map(run_one_seed, tasks), start=1):
            seed, sha, one_daily, one_interval = result
            scenarios_sha[seed] = sha
            daily.extend(one_daily)
            interval.extend(one_interval)
            if checkpoint_dir and completed % 5 == 0:
                pd.DataFrame(daily).to_csv(Path(checkpoint_dir)/"_checkpoint_daily.csv",index=False)
                pd.DataFrame(interval).to_csv(Path(checkpoint_dir)/"_checkpoint_intervals.csv",index=False)
            if completed % 5 == 0:
                print(f"completed {completed}/{days} seeds; elapsed {time.perf_counter()-started:.1f}s",flush=True)
    return pd.DataFrame(daily), pd.DataFrame(interval), scenarios_sha, time.perf_counter()-started


def make_source_p2_reference(days=100, first_seed=1, price=100.0):
    """Run untouched immediate-netting P2 separately from C1-C4 variants."""
    rows = []
    for seed in range(first_seed, first_seed + days):
        originals, scenario = generate_schedule(seed, 0.5)
        sha = fingerprint(originals)
        buckets, _ = run_p2_source(scenario, price)
        normalized = normalize_buckets("P2", "C1", scenario, buckets)
        row = daily_metrics("C1", "P2", seed, sha, scenario, normalized)
        row["configuration"] = "source_reference_P2"
        row["configuration_name"] = "Source P2: immediate schedule netting"
        rows.append(row)
    return pd.DataFrame(rows)


def validate(daily, intervals, scenarios_sha):
    if daily.scenario_sha256.nunique() != len(scenarios_sha):
        raise AssertionError("Not all policies share the same generated scenario set")
    if not (daily.groupby(["configuration", "policy"]).size() == len(scenarios_sha)).all():
        raise AssertionError("A policy/configuration is missing days")
    if not np.allclose(daily.order_fulfillment_rate, 1.0, atol=1e-10):
        raise AssertionError("Some scheduled quantity was not fulfilled")
    if not np.allclose(daily.terminal_inventory, 0.0, atol=5e-4):
        bad = daily.loc[np.abs(daily.terminal_inventory)>5e-4].head()
        raise AssertionError(f"Terminal inventory not zero: {bad}")
    reconstructed = (intervals.inventory_start + intervals.filled_sell_shares
                     - intervals.filled_buy_shares + intervals.external_net_volume)
    if not np.allclose(reconstructed, intervals.inventory_end, atol=5e-4, rtol=1e-10):
        bad = intervals.loc[np.abs(reconstructed-intervals.inventory_end)>5e-4,
                             ["configuration","policy","seed","interval","inventory_start",
                              "filled_buy_shares","filled_sell_shares","external_net_volume","inventory_end"]].head()
        raise AssertionError(f"Interval inventory conservation failed: {bad}")
    c2 = intervals.query("configuration == 'C2' and policy in ['P2','P3']")
    if (c2.inventory_end < -5e-4).any():
        raise AssertionError("C2 P2/P3 nonnegative inventory constraint violated")
    for name in ("C3", "C4"):
        frame = intervals.query("configuration == @name and policy in ['P2','P3']")
        if (frame.opposite_need_shares > 1e-7).any():
            raise AssertionError(f"{name} P2/P3 has an opposite-need trade")
    p2_c1 = intervals.query("configuration == 'C1' and policy == 'P2'").set_index(["seed", "interval"])
    p2_c3 = intervals.query("configuration == 'C3' and policy == 'P2'").set_index(["seed", "interval"])
    p2_c4 = intervals.query("configuration == 'C4' and policy == 'P2'").set_index(["seed", "interval"])
    path_fields = ["external_net_volume", "inventory_end", "impact_current_state",
                   "impact_historical_state", "fee_cost", "current_impact_cost",
                   "historical_impact_cost"]
    if not np.allclose(p2_c1[path_fields], p2_c3[path_fields], atol=5e-7, rtol=1e-10):
        raise AssertionError("C3 no-speculation changed P2 decisions or states despite being redundant")
    if not np.allclose(p2_c3[path_fields], p2_c4[path_fields], atol=5e-7, rtol=1e-10):
        raise AssertionError("C4 changed P2 execution or signed impact states")
    # Every row's recognized objective reconciles: C4's components are a
    # separate raw signed diagnostic and its objective is fee + absolute impact.
    # P1 remains the signed reference in every configuration. Only P2/P3 use
    # C4's absolute-combined-impact objective.
    absolute_objective = intervals.configuration.eq("C4") & intervals.policy.isin(["P2", "P3"])
    signed = ~absolute_objective
    if not np.allclose(
        intervals.loc[absolute_objective, "absolute_total_impact_penalty"],
        (intervals.loc[absolute_objective, "current_impact_cost"]
         + intervals.loc[absolute_objective, "historical_impact_cost"]).abs(),
        atol=2e-7, rtol=1e-9,
    ):
        raise AssertionError("C4 impact penalty is not |x_t(G_t+J_t)|/100")
    if not np.allclose(intervals.loc[signed,"total_execution_cost"],
        intervals.loc[signed,"fee_cost"]+intervals.loc[signed,"current_impact_cost"]+
        intervals.loc[signed,"historical_impact_cost"], atol=2e-7, rtol=1e-9):
        raise AssertionError("Signed impact daily cost does not reconcile")
    if not np.allclose(intervals.loc[~signed,"total_execution_cost"],
        intervals.loc[~signed,"fee_cost"]+intervals.loc[~signed,"absolute_total_impact_penalty"], atol=2e-7, rtol=1e-9):
        raise AssertionError("C4 fee plus absolute-impact cost does not reconcile")


def summarize(daily):
    metrics = ["fee_dollars","current_impact_cost_dollars","historical_impact_cost_dollars",
       "signed_total_impact_cost_dollars","absolute_total_impact_penalty_dollars",
       "total_execution_cost_dollars","mean_inventory","mean_absolute_inventory",
       "peak_absolute_inventory","minimum_inventory","maximum_inventory","terminal_inventory",
       "negative_inventory_intervals","positive_inventory_intervals","external_buy_volume",
       "external_sell_volume","external_gross_volume","external_net_volume",
       "opposite_need_volume","opposite_need_pct_external_volume","order_fulfillment_rate"]
    rows=[]
    for (cfg,pol), group in daily.groupby(["configuration","policy"]):
        for m in metrics:
            vals=group[m].astype(float)
            sd=float(vals.std(ddof=1)) if len(vals)>1 else 0.0
            half=1.96*sd/math.sqrt(len(vals)) if len(vals)>1 else 0.0
            rows.append(dict(configuration=cfg,policy=pol,metric=m,n=len(vals),mean=float(vals.mean()),
                sd=sd,min=float(vals.min()),max=float(vals.max()),ci95_low=float(vals.mean()-half),ci95_high=float(vals.mean()+half)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days",type=int,default=100)
    p.add_argument("--first-seed",type=int,default=1)
    p.add_argument("--output",default=str(OUT))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.days != 100:
        print("Note: requested capstone design is 100 days; output records the selected day count.")
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    daily,intervals,scenario_hashes,elapsed=make_runs(
        args.days,args.first_seed,workers=args.workers,checkpoint_dir=out)
    # Save raw outputs before final validation so a failed assertion leaves the
    # full experiment available for inspection rather than discarding a long run.
    daily.to_csv(out/"daily_metrics.csv",index=False)
    intervals.to_csv(out/"interval_results.csv",index=False)
    summarize(daily).to_csv(out/"summary_statistics.csv",index=False)
    make_source_p2_reference(args.days,args.first_seed).to_csv(
        out/"p2_source_reference_daily.csv",index=False)
    validate(daily,intervals,scenario_hashes)
    manifest=dict(days=args.days,first_seed=args.first_seed,cv=0.5,price=100.0,
        fee_cents_per_share=FEE,impact_alpha=ALPHA,impact_decay_weights=WEIGHTS.tolist(),
        interval_count=N_INTERVALS,interval_minutes=5,scenario_fingerprints=scenario_hashes,
        p2_reference="Source src.strategies.p2_netting.run_p2 is untouched and retained as a separate reference. All four experimental configurations use models.run_p2_carry_heuristic: same-interval netting, equal split of known signed need over remaining intervals, terminal inventory zero; C2 adds only I_t>=0, C3/C4 no-speculation is redundant by construction, and C4 changes only reported P2 cost.",
        p2_source_reference_file="results/tables/alternative_configs/p2_source_reference_daily.csv",
        p3_reference="C1 arrival-fill P3 is retained as an implementation reference; C1 schedule-fill P3 and C2-C4 use the same scheduled fills as experimental P2 and are the primary policy comparison",
        absolute_impact_formula="C4 P2/P3 only: fee + abs(x * (G + J))/100; P1 remains signed baseline; raw signed components retained as diagnostics",
        solver="SciPy SLSQP with multi-start feasible/local solutions; no global-optimality claim",
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        workers=args.workers,elapsed_seconds=elapsed,validation="passed")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    for checkpoint in (out/"_checkpoint_daily.csv",out/"_checkpoint_intervals.csv"):
        checkpoint.unlink(missing_ok=True)
    print(f"Wrote {len(daily)} daily rows and {len(intervals)} interval rows to {out}")
    print(daily.groupby(["configuration","policy"]).total_execution_cost_dollars.mean().round(2).to_string())


if __name__ == "__main__":
    main()
