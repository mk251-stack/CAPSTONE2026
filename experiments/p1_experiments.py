"""Repeated-day P1 experiments and a shared comparison interface.

Run from the repository root:
python -m experiments.p1_experiments

No additional packages are required.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from src.strategies.p1_baseline import (
    ALPHA,
    FEE,
    TYPES,
    generate_schedule,
    run_p1,
)


def p1_adapter(original_orders, scenario, reference_price):
    """Connect the unchanged P1 function to the common interface."""
    return run_p1(scenario, reference_price)


# Every policy adapter receives:
#   original_orders, scenario, reference_price
#
# Every adapter returns:
#   bucket results, trader-level cost records
#
# Online optimizers must not receive future information prematurely.
POLICIES = {"P1": p1_adapter}

COST_FIELDS = (
    "fee_dollars",
    "current_impact_cost_dollars",
    "old_impact_cost_dollars",
    "total_cost_dollars",
)


def fingerprint(originals):
    """Identify the exact generated original orders."""
    content = json.dumps(
        originals,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode()).hexdigest()


def describe(values):
    """Calculate statistics across simulated days.

    The confidence interval estimates the expected daily value.
    It is not an interval containing 95% of individual days.
    """
    values = list(values)

    if not values:
        return dict(
            n=0,
            mean=None,
            sd=None,
            ci95_low=None,
            ci95_high=None,
        )

    mean = statistics.mean(values)

    if len(values) < 2:
        return dict(
            n=1,
            mean=mean,
            sd=None,
            ci95_low=None,
            ci95_high=None,
        )

    sd = statistics.stdev(values)
    half = 1.96 * sd / math.sqrt(len(values))

    return dict(
        n=len(values),
        mean=mean,
        sd=sd,
        ci95_low=mean - half,
        ci95_high=mean + half,
    )


def write_csv(path, rows):
    """Write records, allowing failed runs to have fewer fields."""
    if not rows:
        return

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize_run(
    buckets,
    trades,
    scenario,
    price,
    expected_shares,
):
    """Check a policy's results and calculate common daily metrics."""
    if len(buckets) != len(scenario.orders_by_interval):
        raise AssertionError(
            "Policy must return one row per bucket"
        )

    expected_buckets = list(
        range(1, len(buckets) + 1)
    )

    if [row["bucket"] for row in buckets] != expected_buckets:
        raise AssertionError(
            "Missing, duplicate or out-of-order buckets"
        )

    for row in buckets:
        for key in COST_FIELDS:
            if not math.isfinite(row[key]):
                raise AssertionError(
                    f"Nonfinite cost: {key}"
                )

        component_total = math.fsum(
            row[key] for key in COST_FIELDS[:3]
        )

        if not math.isclose(
            row["total_cost_dollars"],
            component_total,
            abs_tol=1e-9,
            rel_tol=1e-10,
        ):
            raise AssertionError(
                "Bucket costs do not reconcile"
            )

    result = {
        key: math.fsum(row[key] for row in buckets)
        for key in COST_FIELDS
    }

    buys = math.fsum(
        row["external_buy_shares"]
        for row in buckets
    )
    sells = math.fsum(
        row["external_sell_shares"]
        for row in buckets
    )

    signed_input = math.fsum(
        float(order.signed_quantity)
        for slot in scenario.orders_by_interval
        for order in slot
    )

    # With zero starting and ending desk inventory,
    # external net execution must equal net trader demand.
    if not math.isclose(
        buys - sells,
        signed_input,
        rel_tol=1e-10,
        abs_tol=1e-7,
    ):
        raise AssertionError(
            "Net execution differs from input "
            "(terminal inventory not zero)"
        )

    if buys < 0 or sells < 0:
        raise AssertionError(
            "External side quantities cannot be negative"
        )

    if not math.isclose(
        result["fee_dollars"],
        (buys + sells) * FEE / 100,
        abs_tol=1e-8,
        rel_tol=1e-10,
    ):
        raise AssertionError(
            "Fees disagree with external volume"
        )

    for key in COST_FIELDS:
        allocated_cost = math.fsum(
            row[key] for row in trades
        )

        if not math.isclose(
            result[key],
            allocated_cost,
            abs_tol=1e-8,
            rel_tol=1e-10,
        ):
            raise AssertionError(
                "Trader allocations do not reconcile "
                "to policy costs"
            )

    # Desk policies must explicitly record matched shares,
    # counting each buyer/seller match once.
    matched = math.fsum(
        row.get("matched_shares_one_side", 0)
        for row in buckets
    )

    # Use the SAME original gross reference value across policies.
    reference_value = expected_shares * price

    result.update(
        scheduled_shares=expected_shares,
        external_shares=buys + sells,
        matched_shares_one_side=matched,
        netting_rate=2 * matched / expected_shares,
        gross_reference_value_dollars=reference_value,
        cost_basis_points=(
            10000
            * result["total_cost_dollars"]
            / reference_value
        ),
    )

    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--replications",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--sensitivity-days",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--first-seed",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--reference-price",
        type=float,
        default=100,
    )
    parser.add_argument(
        "--output",
        default="results/tables/p1_experiments",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["baseline", "cv_low", "cv_high"],
        choices=["baseline", "cv_low", "cv_high"],
    )

    args = parser.parse_args()

    if args.replications < 2 or args.sensitivity_days < 2:
        parser.error(
            "Use at least two replications per case"
        )

    if (
        not math.isfinite(args.reference_price)
        or args.reference_price <= 0
    ):
        parser.error(
            "Reference price must be finite and positive"
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    cv_by_case = dict(
        baseline=0.5,
        cv_low=0.25,
        cv_high=1.0,
    )

    daily = []
    type_daily = []
    checks = []
    scenarios = []
    moments = {}

    started = time.perf_counter()

    for case in args.cases:
        n = (
            args.replications
            if case == "baseline"
            else args.sensitivity_days
        )

        for seed in range(
            args.first_seed,
            args.first_seed + n,
        ):
            originals, scenario = generate_schedule(
                seed,
                cv_by_case[case],
            )

            sha = fingerprint(originals)

            scenarios.append(
                dict(
                    case=case,
                    seed=seed,
                    scenario_sha256=sha,
                )
            )

            quantity = math.fsum(
                float(row["quantity"])
                for row in originals
            )

            # Accumulate generated order sizes for an input check.
            for order in originals:
                key = (case, order["trader_type"])
                moment = moments.setdefault(
                    key,
                    [0, 0.0, 0.0],
                )

                q = float(order["quantity"])
                moment[0] += 1
                moment[1] += q
                moment[2] += q * q

            counts = {
                kind: sum(
                    row["trader_type"] == kind
                    for row in originals
                )
                for kind, *_ in TYPES
            }

            expected_counts = dict(
                F1=96,
                F2=48,
                M1=30,
                M2=10,
                S1=4,
                S2=3,
            )

            if counts != expected_counts:
                raise AssertionError(
                    "Original order counts differ "
                    "from specification"
                )

            checks.append(
                dict(
                    case=case,
                    seed=seed,
                    original_orders=len(originals),
                    traders=len(
                        {
                            row["pod_id"]
                            for row in originals
                        }
                    ),
                    quantity_check="passed",
                )
            )

            # Each registered policy receives the same input day.
            # Each policy calculates its own impact history.
            for name, run in POLICIES.items():
                base = dict(
                    case=case,
                    seed=seed,
                    policy=name,
                    scenario_sha256=sha,
                    cv=cv_by_case[case],
                )

                start = time.perf_counter()

                try:
                    buckets, trades = run(
                        originals,
                        scenario,
                        args.reference_price,
                    )

                    result = summarize_run(
                        buckets,
                        trades,
                        scenario,
                        args.reference_price,
                        quantity,
                    )

                    if name == "P1" and not math.isclose(
                        result["external_shares"],
                        quantity,
                        abs_tol=1e-7,
                        rel_tol=1e-12,
                    ):
                        raise AssertionError(
                            "P1 must execute all gross "
                            "shares externally"
                        )

                    allocated = []

                    for kind, *_ in TYPES:
                        rows = [
                            row
                            for row in trades
                            if row["trader_type"] == kind
                        ]

                        # Use original requested shares,
                        # including internally matched quantities.
                        q = math.fsum(
                            float(row["quantity"])
                            for row in originals
                            if row["trader_type"] == kind
                        )

                        cost = math.fsum(
                            row["total_cost_dollars"]
                            for row in rows
                        )

                        allocated.append(
                            dict(
                                base,
                                trader_type=kind,
                                scheduled_shares=q,
                                cost_dollars=cost,
                                cost_per_share_dollars=cost / q,
                            )
                        )

                    type_daily.extend(allocated)

                    daily.append(
                        dict(
                            base,
                            status="ok",
                            error="",
                            runtime_seconds=(
                                time.perf_counter() - start
                            ),
                            **result,
                        )
                    )

                except Exception as exc:
                    # Retain failures rather than silently dropping days.
                    daily.append(
                        dict(
                            base,
                            status="failed",
                            error=str(exc),
                            runtime_seconds=(
                                time.perf_counter() - start
                            ),
                        )
                    )

            completed = seed - args.first_seed + 1

            if completed % 100 == 0:
                print(
                    f"{case}: {completed}/{n} days",
                    flush=True,
                )

    # Summarize costs and other daily metrics.
    summary = []

    metrics = (
        *COST_FIELDS,
        "external_shares",
        "cost_basis_points",
        "netting_rate",
    )

    for case in args.cases:
        for policy in POLICIES:
            good = [
                row
                for row in daily
                if row["case"] == case
                and row["policy"] == policy
                and row["status"] == "ok"
            ]

            attempted = [
                row
                for row in daily
                if row["case"] == case
                and row["policy"] == policy
            ]

            for metric in metrics:
                summary.append(
                    dict(
                        case=case,
                        policy=policy,
                        metric=metric,
                        failed_days=(
                            len(attempted) - len(good)
                        ),
                        **describe(
                            row[metric] for row in good
                        ),
                    )
                )

    # Paired savings are available once another policy is registered.
    pairs = []

    base_by_key = {
        (row["case"], row["seed"]): row
        for row in daily
        if row["policy"] == "P1"
        and row["status"] == "ok"
    }

    for row in daily:
        if row["policy"] == "P1" or row["status"] != "ok":
            continue

        base = base_by_key.get(
            (row["case"], row["seed"])
        )

        if base is None:
            continue

        if (
            base["scenario_sha256"]
            != row["scenario_sha256"]
        ):
            raise AssertionError(
                "Cannot pair different scenarios"
            )

        pairs.append(
            dict(
                case=row["case"],
                seed=row["seed"],
                policy=row["policy"],
                savings_dollars=(
                    base["total_cost_dollars"]
                    - row["total_cost_dollars"]
                ),
            )
        )

    pair_summary = []

    for case in args.cases:
        for policy in POLICIES:
            rows = [
                row
                for row in pairs
                if row["case"] == case
                and row["policy"] == policy
            ]

            if rows:
                pair_summary.append(
                    dict(
                        case=case,
                        policy=policy,
                        fraction_days_saving=(
                            sum(
                                row["savings_dollars"] > 0
                                for row in rows
                            )
                            / len(rows)
                        ),
                        **describe(
                            row["savings_dollars"]
                            for row in rows
                        ),
                    )
                )

    # Compare generated order-size moments with their targets.
    size_checks = []

    for (case, kind), (n, total, sumsq) in moments.items():
        mean = total / n

        sd = math.sqrt(
            max(
                0,
                (sumsq - n * mean * mean) / (n - 1),
            )
        )

        target = next(
            row[4]
            for row in TYPES
            if row[0] == kind
        )

        size_checks.append(
            dict(
                case=case,
                trader_type=kind,
                generated_orders=n,
                target_mean=target,
                observed_mean=mean,
                observed_sd=sd,
                target_cv=cv_by_case[case],
                observed_cv=sd / mean,
            )
        )

    outputs = [
        ("daily_results.csv", daily),
        ("summary.csv", summary),
        ("type_daily_results.csv", type_daily),
        ("scenario_index.csv", scenarios),
        ("order_size_check.csv", size_checks),
        ("accounting_checks.csv", checks),
        ("paired_savings.csv", pairs),
        ("paired_summary.csv", pair_summary),
    ]

    for filename, rows in outputs:
        write_csv(output / filename, rows)

    # Record configuration and source fingerprints for reproducibility.
    sources = [
        Path(__file__),
        Path("src/strategies/p1_baseline.py"),
        Path("src/simulation/models.py"),
    ]

    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        arguments=vars(args),
        policies=list(POLICIES),
        fee_cents_per_share=FEE,
        impact_coefficient=ALPHA,
        recovery_buckets=6,
        source_sha256={
            str(path): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sources
        },
        confidence_interval=(
            "mean +/- 1.96 * sample SD / sqrt(n); "
            "approximate 95%"
        ),
        elapsed_seconds=time.perf_counter() - started,
        failed_runs=sum(
            row["status"] == "failed"
            for row in daily
        ),
    )

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))

    for row in summary:
        if row["metric"] == "total_cost_dollars":
            print(row)

    if manifest["failed_runs"]:
        raise SystemExit(
            "Some policy runs failed; "
            "inspect daily_results.csv"
        )


if __name__ == "__main__":
    main()
