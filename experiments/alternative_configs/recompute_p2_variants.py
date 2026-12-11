"""Recompute experimental P2 rows on the exact existing 100-day scenarios.

P1 and P3 are retained from the prior validated run because this revision
changes only the P2 experimental mapping. The source P2 implementation is run
separately and saved as an audit reference; it is not mixed into the four
matched-assumption configurations.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from experiments.alternative_configs import models
from experiments.alternative_configs import run_experiment as experiment
from experiments.p1_experiments import fingerprint
from src.strategies.p1_baseline import generate_schedule
from src.strategies.p2_netting import run_p2


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/tables/alternative_configs"
CONFIGS = {
    "C1": {},
    "C2": {"nonnegative_inventory": True},
    "C3": {"no_speculation": True},
    "C4": {"no_speculation": True, "absolute_impact": True},
}


def main() -> None:
    daily_path = DATA / "daily_metrics.csv"
    interval_path = DATA / "interval_results.csv"
    old_daily = pd.read_csv(daily_path)
    old_intervals = pd.read_csv(interval_path, low_memory=False)

    seeds = sorted(old_daily.seed.unique().astype(int).tolist())
    if not seeds:
        raise RuntimeError("No prior daily metrics found; run the full experiment first")
    expected_counts = old_daily.groupby(["configuration", "policy"]).size()
    if not (expected_counts == len(seeds)).all():
        raise AssertionError("Prior results do not contain a complete common-seed design")
    hashes: dict[int, str] = {}
    new_daily: list[dict] = []
    new_intervals: list[dict] = []
    source_reference: list[dict] = []

    for seed in seeds:
        originals, scenario = generate_schedule(seed, 0.5)
        sha = fingerprint(originals)
        old_hashes = old_daily.loc[old_daily.seed.eq(seed), "scenario_sha256"].dropna().unique()
        if len(old_hashes) != 1 or old_hashes[0] != sha:
            raise AssertionError(f"Generated scenario fingerprint changed for seed {seed}")
        hashes[seed] = sha

        # Preserve a separately labeled reference for the untouched, immediate
        # source-P2 implementation. It is intentionally not part of C1-C4.
        source_buckets, _ = run_p2(scenario, 100.0)
        source_rows = experiment.normalize_buckets("P2", "C1", scenario, source_buckets)
        source_daily = experiment.daily_metrics("C1", "P2", seed, sha, scenario, source_rows)
        source_daily["configuration"] = "source_reference_P2"
        source_daily["configuration_name"] = "Source P2: immediate schedule netting"
        source_reference.append(source_daily)

        for configuration, options in CONFIGS.items():
            buckets, _ = models.run_p2_carry_heuristic(
                scenario, 100.0, fill="schedule", **options
            )
            rows = experiment.normalize_buckets(
                "P2", configuration, scenario, buckets, fill="schedule"
            )
            new_daily.append(experiment.daily_metrics(
                configuration, "P2", seed, sha, scenario, rows
            ))
            new_intervals.extend(
                dict(seed=seed, scenario_sha256=sha, **row) for row in rows
            )
        if seed == seeds[0] or (seed - seeds[0] + 1) % 10 == 0 or seed == seeds[-1]:
            print(f"recomputed P2 for seed {seed} ({len(new_daily)//4}/{len(seeds)} days)", flush=True)

    new_daily_df = pd.DataFrame(new_daily)
    new_intervals_df = pd.DataFrame(new_intervals)
    # The previous P2 rows used the old mismatched design. Replace exactly
    # those rows while retaining the already validated, unchanged P1/P3 rows.
    daily = pd.concat([
        old_daily.loc[~old_daily.policy.eq("P2")], new_daily_df
    ], ignore_index=True).sort_values(["configuration", "policy", "seed"])
    intervals = pd.concat([
        old_intervals.loc[~old_intervals.policy.eq("P2")], new_intervals_df
    ], ignore_index=True).sort_values(["configuration", "policy", "seed", "interval"])

    if daily.duplicated(["configuration", "policy", "seed"]).any():
        raise AssertionError("Duplicate daily rows after replacing P2 results")
    if intervals.duplicated(["configuration", "policy", "seed", "interval"]).any():
        raise AssertionError("Duplicate interval rows after replacing P2 results")
    # Re-run the same completeness, inventory, cost, and order-flow assertions
    # used by the full experiment before publishing the merged output.
    experiment.validate(daily, intervals, hashes)

    daily.to_csv(daily_path, index=False)
    intervals.to_csv(interval_path, index=False)
    experiment.summarize(daily).to_csv(DATA / "summary_statistics.csv", index=False)
    pd.DataFrame(source_reference).to_csv(DATA / "p2_source_reference_daily.csv", index=False)

    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["p2_reference"] = (
        "Source src.strategies.p2_netting.run_p2 remains untouched and is saved separately in "
        "p2_source_reference_daily.csv. C1-C4 use the separate experimental equal-split carry "
        "heuristic: same-interval matching, x_t = current known signed net need / remaining "
        "intervals, and terminal inventory zero. C2 adds I_t>=0; C3/C4 sign consistency is "
        "redundant by construction. C4 changes P2's reported objective, not its choices."
    )
    manifest["p2_experimental_rerun"] = {
        "days": len(seeds),
        "seeds": seeds,
        "p1_p3_rows": "retained from prior validated run; their implementations and scenarios are unchanged",
        "p2_rows": "recomputed for C1-C4 and merged only after fingerprint checks",
        "source_reference_file": "results/tables/alternative_configs/p2_source_reference_daily.csv",
    }
    manifest["p2_assumption_checks"] = {
        "C1_signed_inventory_and_flat_close": "passed",
        "C2_nonnegative_inventory": "passed",
        "C3_no_speculation": "passed; redundant for equal-split P2 by construction",
        "C4_no_speculation": "passed; redundant for equal-split P2 by construction",
        "C4_absolute_cost_changes_P2_decisions": False,
        "common_scenario_fingerprints": "passed",
    }
    manifest["validation"] = "passed; P2 rows recomputed and P1/P3 preserved on matching fingerprints"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("P2 replacement validated and saved.")
    print(daily.groupby(["configuration", "policy"])["total_execution_cost_dollars"].mean().round(2).to_string())
    print("Source P2 reference mean cost:", round(float(pd.DataFrame(source_reference).total_execution_cost_dollars.mean()), 2))


if __name__ == "__main__":
    main()
