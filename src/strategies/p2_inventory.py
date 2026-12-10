"""P2 with desk inventory: schedule netting that may carry a long position between buckets.

Same scheduled pieces and costs as P2 (``p2_netting``), plus a cost for holding
inventory. Each trader's scheduled piece is still filled in its own bucket, but
from the desk's book, so the desk position moves by the bucket's net demand.
The desk may not be short (I >= 0). It trades on the exchange only to keep its
position inside a band:

    y(t)      B(t) - S(t), net trader demand (buyers take shares from the desk)
    z(t)      I(t-1) - y(t), position after serving the traders
    U(t)      L * min(1, (T - t) / K), the position limit, shrinking to 0 at the close
    x(t)      max(-z, 0) - max(z - U(t), 0), signed exchange trade
    I(t)      z(t) + x(t), in [0, U(t)]

So the desk buys on the exchange only when buyers need more shares than it holds,
and sells only when sellers leave it above the limit. L is the position limit in
shares and K the number of closing buckets over which it shrinks to zero, so the
desk ends every day flat (I(T) = 0). With L = 0 the rule is exactly P2.

Costs per bucket, in dollars (cents / 100):

    fee              f |x(t)|
    current impact   x(t) G(t),  G(t) = alpha sign(x) sqrt(|x|)
    old impact       x(t) J(t)
    holding          h I(t)     h = cents per share held for one bucket

The default h is a financing cost: a $100 share at 5% a year over 252 days of 78
buckets, about 0.025 cents per share per bucket. It is an assumption of this
variant, not a course parameter; the sweep varies it.

Cost allocation (PROVISIONAL, as in P2): a bucket's exchange cost is charged to
that bucket's traders on the side the desk traded for (buyers when it buys,
sellers when it sells), in proportion to their scheduled shares. Exchange cost
in a bucket with no such traders, and all holding cost, is shared over all of the
day's traders in proportion to their shares, so trader costs always add up to
the policy's total.

FEE, ALPHA and the impact memory are read from ``p2_netting`` at call time, so
the sensitivity runs change them here too.
"""

import math
from collections import defaultdict, deque
from decimal import Decimal

from src.simulation import OrderSide
from src.strategies import p2_netting as _p2

HOLDING_COST = 100 * 100 * 0.05 / (252 * 78)  # cents per share per bucket, about 0.0254
EXCHANGE_KEYS = ("fee_dollars", "current_impact_cost_dollars", "old_impact_cost_dollars")
COST_KEYS = EXCHANGE_KEYS + ("holding_cost_dollars", "total_cost_dollars")


def band(t, T, limit, unwind):
    """Position limit after bucket t (1-based); shrinks to 0 at T."""
    if limit <= 0:
        return 0.0
    if unwind <= 0:
        return limit if t < T else 0.0
    return limit * min(1.0, (T - t) / unwind)


def run_p2_inventory(scenario, reference_price=100.0, limit=5000.0, unwind=6, holding_cost=HOLDING_COST):
    """Run P2 with a long-only position of at most ``limit`` shares, paying ``holding_cost`` per share per bucket."""
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")
    if limit < 0 or unwind < 0 or holding_cost < 0:
        raise ValueError("limit, unwind and holding_cost must be non-negative")

    slots = scenario.orders_by_interval
    T = len(slots)
    G, buckets, trades = [], [], []
    shared = {k: 0.0 for k in COST_KEYS}  # costs spread over the whole day's traders
    daily_sides = {}
    inventory = 0.0
    lots = deque()          # held shares by the bucket whose sellers delivered them, oldest first
    sent_out = [0.0] * T    # exchange shares credited to the bucket whose traders they served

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
        z = inventory - y
        x = max(-z, 0.0) - max(z - upper, 0.0)
        start, inventory = inventory, z + x
        if abs(inventory) < 1e-9:
            inventory = 0.0

        # Credit exchange shares to the traders they served. Buyers short of desk stock are
        # served by this bucket's exchange buy; held shares sold later (above the limit or at
        # the close) count against the bucket whose sellers delivered them, oldest first.
        if y > 0:
            need = y
            while need > 1e-12 and lots:
                u, q = lots[0]
                take = min(q, need)
                need -= take
                if take >= q - 1e-12:
                    lots.popleft()
                else:
                    lots[0] = (u, q - take)
            sent_out[t] += max(x, 0.0)
        elif y < 0:
            lots.append((t, -y))
        excess = max(-x, 0.0)
        while excess > 1e-12 and lots:
            u, q = lots[0]
            take = min(q, excess)
            excess -= take
            sent_out[u] += take
            if take >= q - 1e-12:
                lots.popleft()
            else:
                lots[0] = (u, q - take)

        J = _p2.remaining_impact(t, G)
        g = _p2.signed_impact(x)
        cost = dict(fee_dollars=abs(x) * _p2.FEE / 100, current_impact_cost_dollars=x * g / 100,
                    old_impact_cost_dollars=x * J / 100, holding_cost_dollars=holding_cost * inventory / 100)
        cost["total_cost_dollars"] = math.fsum(cost.values())

        payer_side = OrderSide.BUY if x > 0 else OrderSide.SELL if x < 0 else None
        payer_total = B if x > 0 else S if x < 0 else 0.0
        if x != 0 and payer_total == 0:
            for k in EXCHANGE_KEYS:
                shared[k] += cost[k]
        shared["holding_cost_dollars"] += cost["holding_cost_dollars"]

        for (pod, side), quantity in quantities.items():
            q = float(quantity)
            share = q / payer_total if side is payer_side and payer_total > 0 else 0.0
            filled = min(q, abs(x) * share)
            row = dict(bucket=t + 1, pod_id=pod, trader_type=pod.split("-")[0], side=side.value,
                       quantity=quantity, matched_quantity=q - filled, desk_filled_quantity=filled,
                       **{k: cost[k] * share for k in EXCHANGE_KEYS}, holding_cost_dollars=0.0)
            row["total_cost_dollars"] = math.fsum(row[k] for k in EXCHANGE_KEYS)
            trades.append(row)

        G.append(g)
        buckets.append(dict(
            bucket=t + 1, scheduled_buy_shares=B, scheduled_sell_shares=S,
            matched_shares_one_side=0.0,  # set below, once the day's external volume is known
            external_buy_shares=max(x, 0.0), external_sell_shares=max(-x, 0.0),
            desk_inventory_start=start, desk_inventory_end=inventory, position_limit=upper,
            new_impact=g, old_impact=J, reference_value_dollars=(B + S) * reference_price, **cost))

    if inventory != 0.0:
        raise AssertionError("Desk did not end the day flat")

    shared["total_cost_dollars"] = math.fsum(shared[k] for k in COST_KEYS[:-1])
    if shared["total_cost_dollars"]:
        day_shares = math.fsum(float(r["quantity"]) for r in trades)
        for r in trades:
            w = float(r["quantity"]) / day_shares
            for k in COST_KEYS:
                r[k] += shared[k] * w

    # Shares not sent to the exchange were crossed by the desk, now or across buckets.
    # matched_shares_one_side keeps the runner's meaning (netting rate = 2 * matched / scheduled)
    # and is credited to the bucket whose traders were served, so it is never negative and
    # its daily total equals (scheduled - external) / 2.
    for r, out in zip(buckets, sent_out):
        gross = r["scheduled_buy_shares"] + r["scheduled_sell_shares"]
        r["matched_shares_one_side"] = max(gross - out, 0.0) / 2

    return buckets, trades
