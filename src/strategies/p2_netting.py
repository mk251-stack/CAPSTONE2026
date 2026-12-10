"""P2 schedule netting on the same scheduled pieces as P1.

A central desk receives every trader's scheduled pieces. In each bucket it
offsets opposing shares internally and executes only the signed residual on the
exchange. Nothing waits, so desk inventory is zero after every bucket.

Within bucket t (code interval t, displayed bucket t + 1):
    B(t), S(t)   scheduled buy and sell shares (each trader's pieces combined)
    matched      min(B, S), counted once per side
    x(t)         B - S, the signed external desk trade
    J(t)         remaining historical impact from earlier buckets
    G(t)         alpha * sign(x) * sqrt(|x|), in cents/share
    cost         [f |x| + x G(t) + x J(t)] / 100, in dollars

Constants, the impact-memory rule and the input days are imported from
``p1_baseline`` so P1 and P2 cannot drift apart.

Cost allocation to traders (PROVISIONAL, needs team agreement): the bucket's
desk cost is charged to traders on the excess side in proportion to their
scheduled shares, i.e. to the shares the desk actually filled under pro-rata
matching. Traders on the short side are fully matched and pay nothing in that
bucket. The allocation never changes the policy's total cost.
"""

import math
from collections import defaultdict
from decimal import Decimal

from src.simulation import OrderSide
from src.strategies.p1_baseline import ALPHA, FEE, remaining_impact


def signed_impact(x):
    """New signed impact in cents/share for one signed external trade."""
    if x == 0:
        return 0.0
    return math.copysign(ALPHA * math.sqrt(abs(x)), x)


def run_p2(scenario, reference_price=100.0):
    """Execute the scheduled pieces with same-bucket netting.

    Returns ``buckets, trades`` in the format used by
    ``experiments.p1_experiments``.
    """
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")

    G = []
    buckets = []
    trades = []
    daily_sides = {}

    for t, orders in enumerate(scenario.orders_by_interval):

        # Combine overlapping pieces belonging to the same trader.
        quantities = defaultdict(Decimal)
        for order in orders:
            previous_side = daily_sides.setdefault(order.pod_id, order.side)
            if previous_side != order.side:
                raise ValueError("P2 input must use one direction per pod/day")
            quantities[(order.pod_id, order.side)] += order.quantity

        B = math.fsum(float(q) for (_, s), q in quantities.items() if s is OrderSide.BUY)
        S = math.fsum(float(q) for (_, s), q in quantities.items() if s is OrderSide.SELL)

        matched = min(B, S)
        x = B - S

        # Old impact from earlier buckets only, then this bucket's trade.
        J = remaining_impact(t, G)
        g = signed_impact(x)

        fee = abs(x) * FEE / 100
        current = x * g / 100
        old = x * J / 100
        total = fee + current + old

        # Allocate to the excess side in proportion to scheduled shares.
        if x > 0:
            payer_side, payer_total = OrderSide.BUY, B
        elif x < 0:
            payer_side, payer_total = OrderSide.SELL, S
        else:
            payer_side, payer_total = None, 0.0

        for (pod, side), quantity in quantities.items():
            q = float(quantity)
            if side is payer_side and payer_total > 0:
                share = q / payer_total
                filled = abs(x) * share
            else:
                share = 0.0
                filled = 0.0
            trades.append(
                dict(
                    bucket=t + 1,
                    pod_id=pod,
                    trader_type=pod.split("-")[0],
                    side=side.value,
                    quantity=quantity,
                    matched_quantity=q - filled,
                    desk_filled_quantity=filled,
                    fee_dollars=fee * share,
                    current_impact_cost_dollars=current * share,
                    old_impact_cost_dollars=old * share,
                    total_cost_dollars=total * share,
                )
            )

        G.append(g)

        buckets.append(
            dict(
                bucket=t + 1,
                scheduled_buy_shares=B,
                scheduled_sell_shares=S,
                matched_shares_one_side=matched,
                external_buy_shares=max(x, 0.0),
                external_sell_shares=max(-x, 0.0),
                desk_inventory_end=0.0,
                new_impact=g,
                old_impact=J,
                reference_value_dollars=(B + S) * reference_price,
                fee_dollars=fee,
                current_impact_cost_dollars=current,
                old_impact_cost_dollars=old,
                total_cost_dollars=total,
            )
        )

    # Every scheduled share is either matched internally or traded externally.
    gross = math.fsum(float(o.quantity) for slot in scenario.orders_by_interval for o in slot)
    accounted = math.fsum(
        2 * row["matched_shares_one_side"] + row["external_buy_shares"] + row["external_sell_shares"]
        for row in buckets
    )
    if not math.isclose(gross, accounted, rel_tol=1e-12, abs_tol=1e-9):
        raise AssertionError("Matched plus external shares do not reconcile")

    return buckets, trades
