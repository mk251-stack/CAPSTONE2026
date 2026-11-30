"""P1 direct routing and a reusable input day for all policies."""

import argparse
import csv
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from random import Random

from src.simulation import DayScenario, Order, OrderSide


# One day contains 78 five-minute buckets.
T = 78

# Working fee value: cents per share.
FEE = 0.3

# Square-root coefficient producing impact in cents per share.
ALPHA = 0.02

# Type, trader count, window, original orders/day, mean shares.
# S2 uses every remaining bucket from its starting bucket.
TYPES = [
    ("F1", 16, 1, 6, 1000),
    ("F2", 12, 2, 4, 1500),
    ("M1", 10, 4, 3, 3000),
    ("M2", 5, 6, 2, 5000),
    ("S1", 4, 26, 1, 10000),
    ("S2", 3, None, 1, 20000),
]


def remaining_impact(t, G):
    """Return old impact in cents/share.

    t is the current ZERO-BASED interval.
    G contains previously generated signed impacts.

    Lag weights are 5/6, 4/6, 3/6, 2/6, and 1/6.
    An impact six buckets old has disappeared.
    """
    return math.fsum(
        (6 - h) / 6 * G[t - h]
        for h in range(1, min(5, t) + 1)
    )


def generate_schedule(seed=42, cv=0.5):
    """Generate original orders and their fixed execution schedules.

    Returns:
        originals: original-order records.
        scenario: scheduled pieces using the existing DayScenario format.

    Working assumptions:
        Independent starting-time draws.
        Overlapping orders allowed.
        Lognormal order-size coefficient of variation = cv.
        Fractional shares allowed.
    """
    if not math.isfinite(cv) or cv < 0:
        raise ValueError("cv must be finite and nonnegative")

    rng = Random(seed)
    sigma = math.sqrt(math.log1p(cv * cv))

    originals = []
    slots = [[] for _ in range(T)]

    for kind, count, window, signals, mean in TYPES:
        for number in range(1, count + 1):
            pod = f"{kind}-{number:02d}"

            # One fair buy/sell draw per trader for the entire day.
            side = rng.choice([OrderSide.BUY, OrderSide.SELL])

            for n in range(1, signals + 1):

                # Eligible starting buckets are displayed as 1 through 78.
                if kind == "S2":
                    latest = 12
                else:
                    timing_limit = 39 if kind == "S1" else T
                    latest = min(timing_limit, T - window + 1)

                a = rng.randint(1, latest)

                # S2 executes from its starting bucket through day-end.
                w = T - a + 1 if kind == "S2" else window

                # Set lognormal parameters to preserve the table's mean.
                mu = math.log(mean) - sigma * sigma / 2
                q = Decimal(str(rng.lognormvariate(mu, sigma)))

                order_id = f"{pod}-{n}"

                originals.append(
                    dict(
                        original_order_id=order_id,
                        pod_id=pod,
                        trader_type=kind,
                        side=side.value,
                        start_bucket=a,
                        window_slots=w,
                        quantity=q,
                    )
                )

                # Divide the original order equally across its window.
                piece = q / Decimal(w)

                # Decimal division can round repeating fractions.
                # Keep equal pieces and check totals to 1e-12 shares.
                for j in range(w):
                    interval = a - 1 + j

                    slots[interval].append(
                        Order(
                            order_id=f"{order_id}:piece-{j + 1}",
                            pod_id=pod,
                            interval=interval,
                            side=side,
                            quantity=piece,
                        )
                    )

    scenario = DayScenario(
        tuple(tuple(slot) for slot in slots),
        scenario_id=f"seed-{seed}-cv-{cv}",
    )

    # Verify every original order has the right number of pieces
    # and that its scheduled quantity matches its original quantity.
    for original in originals:
        pieces = [
            order
            for slot in scenario.orders_by_interval
            for order in slot
            if order.order_id.rsplit(":piece-", 1)[0]
            == original["original_order_id"]
        ]

        if len(pieces) != original["window_slots"]:
            raise AssertionError("Incorrect number of scheduled pieces")

        scheduled_quantity = sum(
            (order.quantity for order in pieces),
            Decimal(0),
        )

        if (
            abs(scheduled_quantity - original["quantity"])
            > Decimal("1e-12")
        ):
            raise AssertionError(
                "Scheduled quantity differs from original"
            )

    return originals, scenario


def run_p1(scenario, reference_price=100.0):
    """Execute all scheduled shares directly, without matching.

    Returns:
        buckets: market-level results for every bucket.
        trades: execution and cost records by trader and bucket.

    Quantities remain Decimal for aggregation.
    Cost and square-root calculations use floating-point arithmetic.
    """
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError(
            "reference_price must be finite and positive"
        )

    G = []
    buckets = []
    trades = []
    daily_sides = {}

    for t, orders in enumerate(scenario.orders_by_interval):

        # Combine overlapping pieces belonging to the same trader.
        quantities = defaultdict(Decimal)

        for order in orders:
            previous_side = daily_sides.setdefault(
                order.pod_id,
                order.side,
            )

            if previous_side != order.side:
                raise ValueError(
                    "P1 input must use one direction per pod/day"
                )

            quantities[(order.pod_id, order.side)] += order.quantity

        # Every buy and sell goes externally.
        B = math.fsum(
            float(quantity)
            for (_, side), quantity in quantities.items()
            if side is OrderSide.BUY
        )

        S = math.fsum(
            float(quantity)
            for (_, side), quantity in quantities.items()
            if side is OrderSide.SELL
        )

        # Only earlier buckets contribute to old impact.
        J = remaining_impact(t, G)

        current_trades = []

        for (pod, side), quantity in quantities.items():
            x = float(quantity)
            sign = 1 if side is OrderSide.BUY else -1

            # All three costs are converted from cents to dollars.
            fee = x * FEE / 100
            own = x * ALPHA * math.sqrt(x) / 100
            old = sign * x * J / 100

            row = dict(
                bucket=t + 1,
                pod_id=pod,
                trader_type=pod.split("-")[0],
                side=side.value,
                quantity=quantity,
                fee_dollars=fee,
                current_impact_cost_dollars=own,
                old_impact_cost_dollars=old,
                total_cost_dollars=fee + own + old,
            )

            current_trades.append(row)
            trades.append(row)

        # Aggregate new signed impact affects later buckets.
        # It is distinct from each trader's current impact charge.
        G.append(
            ALPHA * (math.sqrt(B) - math.sqrt(S))
        )

        bucket_row = dict(
            bucket=t + 1,
            external_buy_shares=B,
            external_sell_shares=S,
            new_impact=G[-1],
            old_impact=J,
            reference_value_dollars=(B + S) * reference_price,
        )

        for field in (
            "fee_dollars",
            "current_impact_cost_dollars",
            "old_impact_cost_dollars",
            "total_cost_dollars",
        ):
            bucket_row[field] = math.fsum(
                row[field] for row in current_trades
            )

        buckets.append(bucket_row)

    # Verify total execution equals the supplied scheduled quantity.
    expected = math.fsum(
        float(order.quantity)
        for slot in scenario.orders_by_interval
        for order in slot
    )

    executed = math.fsum(
        float(row["quantity"]) for row in trades
    )

    if not math.isclose(
        expected,
        executed,
        rel_tol=1e-12,
        abs_tol=1e-9,
    ):
        raise AssertionError(
            "Execution quantities do not reconcile"
        )

    return buckets, trades


def save_csv(path, rows):
    """Write records to a CSV file."""
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=float, default=0.5)
    parser.add_argument(
        "--reference-price",
        type=float,
        default=100.0,
    )
    parser.add_argument(
        "--output",
        default="results/tables/p1_seed42",
    )

    args = parser.parse_args()

    originals, scenario = generate_schedule(
        args.seed,
        args.cv,
    )

    buckets, trades = run_p1(
        scenario,
        args.reference_price,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Preserve individual pieces and original-order identifiers.
    # interval uses the repository convention: 0 through 77.
    # bucket uses presentation numbering: 1 through 78.
    schedule = [
        dict(
            original_order_id=order.order_id.rsplit(
                ":piece-", 1
            )[0],
            order_id=order.order_id,
            pod_id=order.pod_id,
            interval=order.interval,
            bucket=order.interval + 1,
            side=order.side.value,
            quantity=order.quantity,
        )
        for slot in scenario.orders_by_interval
        for order in slot
    ]

    save_csv(output / "original_orders.csv", originals)
    save_csv(output / "schedule.csv", schedule)
    save_csv(output / "p1_buckets.csv", buckets)
    save_csv(output / "p1_trades.csv", trades)

    shares = math.fsum(
        float(row["quantity"]) for row in trades
    )

    print(
        f"P1: 50 traders, {len(originals)} original orders, "
        f"{T} buckets"
    )

    print(
        f"Seed={args.seed}, CV={args.cv}, "
        f"reference price=${args.reference_price}"
    )

    print(
        f"Exchange shares: {shares:,.6f}; "
        "internal matching: 0%"
    )

    for field in (
        "fee_dollars",
        "current_impact_cost_dollars",
        "old_impact_cost_dollars",
        "total_cost_dollars",
    ):
        value = math.fsum(row[field] for row in buckets)
        print(f"{field}: {value:,.6f}")

    cost = math.fsum(
        row["total_cost_dollars"] for row in buckets
    )
    reference_value = math.fsum(
        row["reference_value_dollars"] for row in buckets
    )

    print(
        f"Cost: {10000 * cost / reference_value:.6f} "
        "basis points"
    )

    for kind, *_ in TYPES:
        rows = [
            row for row in trades
            if row["trader_type"] == kind
        ]

        quantity = math.fsum(
            float(row["quantity"]) for row in rows
        )
        type_cost = math.fsum(
            row["total_cost_dollars"] for row in rows
        )

        print(
            f"{kind}: ${type_cost / quantity:.6f} per share"
        )

    print(f"CSV files: {output}")


if __name__ == "__main__":
    main()
