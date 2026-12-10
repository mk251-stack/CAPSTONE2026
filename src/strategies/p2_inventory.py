"""P2 with desk inventory: schedule netting that may carry a position between buckets.

Same scheduled pieces and costs as P2 (``p2_netting``). The difference is when
the desk goes to the exchange. Each trader's scheduled piece is still filled in
its own bucket, but from the desk's book, so the desk position moves by the
bucket's net demand. The desk trades on the exchange only to keep that
position inside a band:

    y(t)      B(t) - S(t), net trader demand (buyers take shares from the desk)
    z(t)      I(t-1) - y(t), position after serving the traders
    band(t)   [lower(t), upper(t)], with upper(t) = L * min(1, (T - t) / K)
              lower(t) = -upper(t) if shorts are allowed, else 0   (I >= 0)
    x(t)      max(lower(t) - z, 0) - max(z - upper(t), 0), signed exchange trade
    I(t)      z(t) + x(t)

L is the position limit in shares and K the number of closing buckets over
which the band shrinks to zero, so the desk ends every day flat (I(T) = 0).
With L = 0 the rule is exactly P2. Holding a position costs nothing here
because the price is constant; only fees and impact on x(t) are charged, as in
P2: [f |x| + x G(t) + x J(t)] / 100 dollars, G(t) = alpha sign(x) sqrt(|x|).

Cost allocation (PROVISIONAL, as in P2): a bucket's exchange cost is charged
to that bucket's traders on the side the desk traded for (buyers when it buys,
sellers when it sells), in proportion to their scheduled shares. A cost that
lands in a bucket with no such traders (for example while unwinding) is shared
over all of the day's traders in proportion to their shares, so trader costs
always add up to the policy's total.

FEE, ALPHA and the impact memory are read from ``p2_netting`` at call time, so
the sensitivity runs change them here too.
"""

import math
from collections import defaultdict
from decimal import Decimal

from src.simulation import OrderSide
from src.strategies import p2_netting as _p2

COST_KEYS = ("fee_dollars", "current_impact_cost_dollars", "old_impact_cost_dollars", "total_cost_dollars")


def band(t, T, limit, unwind):
    """Upper position limit after bucket t (1-based); shrinks to 0 at T."""
    if limit <= 0:
        return 0.0
    if unwind <= 0:
        return limit if t < T else 0.0
    return limit * min(1.0, (T - t) / unwind)


def run_p2_inventory(scenario, reference_price=100.0, limit=5000.0, allow_short=True, unwind=6):
    """Run P2 with a position band of +/- ``limit`` shares (0 to ``limit`` if not ``allow_short``)."""
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")
    if limit < 0 or unwind < 0:
        raise ValueError("limit and unwind must be non-negative")

    slots = scenario.orders_by_interval
    T = len(slots)
    G, buckets, trades, orphan = [], [], [], {k: 0.0 for k in COST_KEYS}
    daily_sides = {}
    inventory = 0.0

    for t, orders in enumerate(slots):
        quantities = defaultdict(Decimal)
        for order in orders:
            previous_side = daily_sides.setdefault(order.pod_id, order.side)
            if previous_side != order.side:
                raise ValueError("P2 input must use one direction per pod/day")
            quantities[(order.pod_id, order.side)] += order.quantity

        B = math.fsum(float(q) for (_, s), q in quantities.items() if s is OrderSide.BUY)
        S = math.fsum(float(q) for (_, s), q in quantities.items() if s is OrderSide.SELL)
        y = B - S

        upper = band(t + 1, T, limit, unwind)
        lower = -upper if allow_short else 0.0
        z = inventory - y
        x = max(lower - z, 0.0) - max(z - upper, 0.0)
        start, inventory = inventory, z + x
        if abs(inventory) < 1e-9:
            inventory = 0.0

        J = _p2.remaining_impact(t, G)
        g = _p2.signed_impact(x)
        cost = dict(fee_dollars=abs(x) * _p2.FEE / 100, current_impact_cost_dollars=x * g / 100,
                    old_impact_cost_dollars=x * J / 100)
        cost["total_cost_dollars"] = math.fsum(cost.values())

        payer_side = OrderSide.BUY if x > 0 else OrderSide.SELL if x < 0 else None
        payer_total = B if x > 0 else S if x < 0 else 0.0
        if x != 0 and payer_total == 0:
            for k in COST_KEYS:
                orphan[k] += cost[k]

        for (pod, side), quantity in quantities.items():
            q = float(quantity)
            share = q / payer_total if side is payer_side and payer_total > 0 else 0.0
            filled = min(q, abs(x) * share)
            trades.append(dict(bucket=t + 1, pod_id=pod, trader_type=pod.split("-")[0], side=side.value,
                               quantity=quantity, matched_quantity=q - filled, desk_filled_quantity=filled,
                               **{k: cost[k] * share for k in COST_KEYS}))

        G.append(g)
        buckets.append(dict(
            bucket=t + 1, scheduled_buy_shares=B, scheduled_sell_shares=S,
            matched_shares_one_side=0.0,  # set below, once the day's external volume is known
            external_buy_shares=max(x, 0.0), external_sell_shares=max(-x, 0.0),
            desk_inventory_start=start, desk_inventory_end=inventory, position_limit=upper,
            new_impact=g, old_impact=J, reference_value_dollars=(B + S) * reference_price, **cost))

    if inventory != 0.0:
        raise AssertionError("Desk did not end the day flat")

    # Costs with no same-side trader in their bucket go to all of the day's traders by shares.
    if any(orphan.values()):
        day_shares = math.fsum(float(r["quantity"]) for r in trades)
        for r in trades:
            w = float(r["quantity"]) / day_shares
            for k in COST_KEYS:
                r[k] += orphan[k] * w

    # Shares not sent to the exchange were crossed by the desk, now or across buckets.
    # matched_shares_one_side keeps the runner's meaning: netting rate = 2 * matched / scheduled.
    for r in buckets:
        gross = r["scheduled_buy_shares"] + r["scheduled_sell_shares"]
        r["matched_shares_one_side"] = (gross - r["external_buy_shares"] - r["external_sell_shares"]) / 2

    return buckets, trades
