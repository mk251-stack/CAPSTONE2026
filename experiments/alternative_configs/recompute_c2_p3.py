"""Recompute only Configuration 2 P3 after an experimental solver change.

Run from the repository root:
  python -m experiments.alternative_configs.recompute_c2_p3 --days 100 --workers 4

The script writes separate recalculation CSVs. It does not replace the main
experiment tables; validate and merge those outputs after the run succeeds.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from experiments.alternative_configs import models
from experiments.alternative_configs.run_experiment import daily_metrics, normalize_buckets
from experiments.p1_experiments import fingerprint
from src.strategies.p1_baseline import generate_schedule


def run_seed(seed: int):
    originals, scenario = generate_schedule(seed, 0.5)
    sha = fingerprint(originals)
    buckets, _ = models.run_p3_variant(
        scenario, fill="schedule", nonnegative_inventory=True
    )
    rows = normalize_buckets("P3", "C2", scenario, buckets, "schedule")
    daily = daily_metrics("C2", "P3", seed, sha, scenario, rows)
    intervals = [dict(seed=seed, scenario_sha256=sha, **r) for r in rows]
    return daily, intervals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path,
                        default=Path("results/tables/alternative_configs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    daily, intervals = [], []
    tasks = range(args.first_seed, args.first_seed + args.days)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, (drow, irows) in enumerate(pool.map(run_seed, tasks), start=1):
            daily.append(drow)
            intervals.extend(irows)
            if count % 5 == 0:
                pd.DataFrame(daily).to_csv(args.output / "_c2_p3_recalc_daily_checkpoint.csv", index=False)
                pd.DataFrame(intervals).to_csv(args.output / "_c2_p3_recalc_intervals_checkpoint.csv", index=False)
                print(f"completed {count}/{args.days} seeds; elapsed {time.perf_counter()-started:.1f}s", flush=True)
    pd.DataFrame(daily).to_csv(args.output / "c2_p3_recalculated_daily.csv", index=False)
    pd.DataFrame(intervals).to_csv(args.output / "c2_p3_recalculated_intervals.csv", index=False)
    print(f"Saved {len(daily)} daily rows and {len(intervals):,} interval rows in {time.perf_counter()-started:.1f}s")


if __name__ == "__main__":
    main()
