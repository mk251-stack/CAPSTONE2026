"""P3 rolling-horizon optimization on the same input days as P1 and P2.

Model: Maria Rosario's "Optimization Model at Time Interval t" (CAPSTONE Opt
Summary 3). A central desk receives each trader's ORIGINAL order when it
arrives and may fill it at any interval up to its deadline, by internal matching
(m) or from desk inventory (f). The desk trades x on the exchange, may hold
positive or negative inventory, and must be flat at the close. At every
interval t it re-solves over tau = t, ..., T using only orders that have
already arrived, implements the decisions for t, and moves on.

Units and conventions follow ``p1_baseline`` and ``p2_netting``:
    code interval t = 0..77, displayed bucket t + 1 = 1..78
    FEE    cents/share, ALPHA cents/sqrt(share), costs reported in dollars
    G(x)   ALPHA * sign(x) * sqrt(|x|)
    J(t)   p1_baseline.remaining_impact(t, G)  (weights 5/6 ... 1/6)
    cost   [FEE |x| + x G(x) + x J] / 100 per interval

FEE, ALPHA and remaining_impact are read from ``p1_baseline`` when
``run_p3`` is called, so ``experiments.p2_sensitivity`` can change them.

How the optimization is solved
------------------------------
The objective depends only on the external trades x. Internal matching and
direct desk fills both move shares between traders and the desk without a fee
or impact, and the inventory equation (constraint C) only sees their net
effect. Because inventory may take either sign, any fill schedule that meets
the deadlines (constraints A and B) is compatible with any x path, and
constraint D reduces to

    sum_{tau=t}^{T} x_tau = -(desk inventory after this interval's fills).

So each re-solve is an exact reduction of the PDF model to the x path, with
in-horizon impact memory included (planned trades raise J for later planned
trades). Writing x = z|z| (so sqrt|x| = |z| and G = ALPHA z) makes every term
continuously differentiable:

    min_z  sum_tau  FEE z^2 + ALPHA |z|^3
                    + z|z| (Jhist_tau + ALPHA sum_h w_h z_{tau-h})
    s.t.   sum_tau  z|z| = X

where Jhist is the part of J due to trades already executed. The problem is
nonconvex (cross terms between intervals). The constraint is removed by
solving for one variable from the others, L-BFGS-B is run from the even split
and from the previous interval's plan, and the better plan is kept. The result
is a local optimum and is never worse than spreading X evenly.

Fill rule (does not change cost): by default each order is filled in full in
the interval it arrives, matching opposite new orders first and taking the
rest from inventory ("arrival"). ``fill="schedule"`` instead fills each order
on the same even schedule P1 and P2 use.

Cost allocation (PROVISIONAL, like P2's): the desk's daily cost, component by
component, is charged to desk-filled shares pro rata. Internally matched
shares pay nothing. The allocation never changes the policy's total cost.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy.optimize import minimize

from src.simulation import OrderSide
from src.strategies import p1_baseline

COST_FIELDS = (
    "fee_dollars",
    "current_impact_cost_dollars",
    "old_impact_cost_dollars",
    "total_cost_dollars",
)


@dataclass
class OriginalOrder:
    """An original order rebuilt from its scheduled pieces."""

    order_id: str
    pod_id: str
    side: OrderSide
    quantity: Decimal
    arrival: int  # code interval of the first piece
    deadline: int  # code interval of the last piece
    pieces: dict  # code interval -> scheduled piece quantity


def original_orders(scenario):
    """Rebuild original orders (arrival, deadline, quantity) from the pieces.

    Piece ids have the form ``<original id>:piece-<j>`` (see
    ``p1_baseline.generate_schedule``); an id without that suffix is treated as
    a one-interval order. The deadline is the last interval of the execution
    window, the convention agreed for all three models.
    """
    grouped = {}
    for slot in scenario.orders_by_interval:
        for piece in slot:
            oid = piece.order_id.rsplit(":piece-", 1)[0]
            order = grouped.get(oid)
            if order is None:
                order = grouped[oid] = OriginalOrder(
                    oid, piece.pod_id, piece.side, Decimal(0), piece.interval, piece.interval, {}
                )
            elif order.side != piece.side or order.pod_id != piece.pod_id:
                raise ValueError(f"Pieces of {oid} disagree on side or pod")
            order.quantity += piece.quantity
            order.arrival = min(order.arrival, piece.interval)
            order.deadline = max(order.deadline, piece.interval)
            order.pieces[piece.interval] = order.pieces.get(piece.interval, Decimal(0)) + piece.quantity
    return sorted(grouped.values(), key=lambda o: (o.arrival, o.order_id))


def memory_weights(remaining_impact, horizon):
    """Lag weights w_h of the (linear) impact-memory rule, found by probing it."""
    t = horizon - 1
    weights = []
    for h in range(1, horizon):
        G = [0.0] * t
        G[t - h] = 1.0
        weights.append(remaining_impact(t, G))
    while weights and weights[-1] == 0:
        weights.pop()
    return np.array(weights, dtype=float)


def _signed_sqrt(x):
    return np.sign(x) * np.sqrt(np.abs(x))


def plan_objective(x, j_hist, weights, fee, alpha):
    """Planned cost in cents of external trades x over the remaining horizon."""
    x = np.asarray(x, dtype=float)
    z = _signed_sqrt(x)
    S = _lagged(z, weights)
    return float(np.sum(fee * np.abs(x) + x * alpha * z + x * (j_hist + alpha * S)))


def _lagged(v, weights):
    """S_k = sum_h w_h v_{k-h}, using only entries inside the horizon."""
    out = np.zeros_like(v)
    for h, w in enumerate(weights, start=1):
        if h < len(v):
            out[h:] += w * v[:-h]
    return out


def _leading(v, weights):
    """L_k = sum_h w_h v_{k+h}, using only entries inside the horizon."""
    out = np.zeros_like(v)
    for h, w in enumerate(weights, start=1):
        if h < len(v):
            out[:-h] += w * v[h:]
    return out


def plan_external_trades(X, j_hist, weights, fee, alpha, warm=None):
    """Solve one rolling-horizon problem.

    Args:
        X: total signed shares the desk must trade from now to the close.
        j_hist: remaining impact (cents/share) at each remaining interval
            caused by trades already executed.
        weights: impact-memory lag weights w_1, w_2, ...
        fee, alpha: cost parameters in cents.
        warm: optional previous plan for these intervals, used as a start.

    Returns:
        (x plan as numpy array, status, planned cost in cents)

    The equality constraint sum z|z| = X is removed by solving for one
    variable z_e (the largest one in the starting plan) from the others, which
    leaves a smooth unconstrained problem for L-BFGS-B. Starts: the even split
    and, when given, the previous plan. The best plan found is returned; it is
    never worse than the even split.
    """
    j_hist = np.asarray(j_hist, dtype=float)
    n = len(j_hist)
    if n == 1:
        x = np.array([float(X)])
        return x, "optimal", plan_objective(x, j_hist, weights, fee, alpha)

    scale = max(abs(X) / n, 1.0)  # keeps the objective near one per interval

    def full(z):
        a = z * np.abs(z)
        S = _lagged(z, weights)
        f = np.sum(fee * z * z + alpha * np.abs(z) ** 3 + a * (j_hist + alpha * S))
        g = (
            2 * fee * z
            + 3 * alpha * z * np.abs(z)
            + 2 * np.abs(z) * (j_hist + alpha * S)
            + alpha * _leading(a, weights)
        )
        return f, g

    uniform = np.full(n, X / n)
    starts = [uniform]
    if warm is not None and len(warm) == n:
        warm = np.asarray(warm, dtype=float)
        starts.append(warm + (X - warm.sum()) / n)

    best_x = uniform
    best_cost = plan_objective(uniform, j_hist, weights, fee, alpha)
    best_status = "ok"  # the even split: feasible, not improved on
    for x0 in starts:
        e = int(np.argmax(np.abs(x0)))
        keep = np.arange(n) != e

        def expand(v, e=e, keep=keep):
            z = np.empty(n)
            z[keep] = v
            r = X - np.sum(v * np.abs(v))
            z[e] = math.copysign(math.sqrt(abs(r)), r)
            return z

        def fun(v, e=e, keep=keep):
            z = expand(v)
            f, g = full(z)
            ze = max(abs(z[e]), 1e-9)
            return f / scale, (g[keep] - g[e] * np.abs(v) / ze) / scale

        res = minimize(
            fun, _signed_sqrt(x0[keep]), jac=True, method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-9},
        )
        z = expand(res.x)
        x = z * np.abs(z)
        if not np.all(np.isfinite(x)):
            continue
        cost = plan_objective(x, j_hist, weights, fee, alpha)
        if cost < best_cost:
            best_x, best_cost = x, cost
            best_status = "optimal" if res.success else "ok"
    return best_x, best_status, best_cost


def run_p3(scenario, reference_price=100.0, fill="arrival"):
    """Run the rolling-horizon desk on one day.

    Returns ``buckets, trades`` in the format of ``run_p1`` and ``run_p2``,
    plus the optional P3 fields read by ``experiments.p2_analysis``.
    """
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")
    if fill not in ("arrival", "schedule"):
        raise ValueError("fill must be 'arrival' or 'schedule'")

    fee, alpha = p1_baseline.FEE, p1_baseline.ALPHA
    remaining_impact = p1_baseline.remaining_impact
    T = len(scenario.orders_by_interval)
    weights = memory_weights(remaining_impact, max(T, 2))

    orders = original_orders(scenario)
    arriving = defaultdict(list)
    for o in orders:
        arriving[o.arrival].append(o)

    remaining = {}  # order id -> unfilled shares (Decimal), known orders only
    known = {}
    inventory = 0.0
    G = []
    plan = None
    buckets, fills = [], []

    for t in range(T):
        # 1. Receive the orders that arrive now; nothing later is visible.
        for o in arriving.get(t, ()):
            known[o.order_id] = o
            remaining[o.order_id] = o.quantity

        # 2. Fill orders (cost-neutral; see module docstring).
        due = {}
        for oid, left in remaining.items():
            if left <= 0:
                continue
            o = known[oid]
            q = left if fill == "arrival" else min(left, o.pieces.get(t, Decimal(0)))
            if t == o.deadline:
                q = left  # never miss a deadline
            if q > 0:
                due[oid] = q
        buy_total = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.BUY)
        sell_total = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.SELL)
        matched = min(buy_total, sell_total)
        for oid, q in due.items():
            o = known[oid]
            side_total = buy_total if o.side is OrderSide.BUY else sell_total
            m = float(q) * matched / side_total if side_total > 0 else 0.0
            fills.append(dict(order=o, bucket=t + 1, quantity=q, matched=m, desk=float(q) - m))
            remaining[oid] = remaining[oid] - q
        inventory += sell_total - buy_total

        # 3. Solve over tau = t..T-1 and implement only x_t.
        # Constraint D: trades from now to the close must flatten the
        # inventory after every known order is filled, including the parts
        # of known orders still to be delivered.
        outstanding = math.fsum(
            float(left) if known[oid].side is OrderSide.BUY else -float(left)
            for oid, left in remaining.items()
        )
        n = T - t
        X = outstanding - inventory
        j_hist = np.array([
            math.fsum(w * G[tau - h] for h, w in enumerate(weights, start=1) if 0 <= tau - h < t)
            for tau in range(t, T)
        ])
        warm = plan[1:] if plan is not None and len(plan) == n + 1 else None
        start = time.perf_counter()
        plan, status, _ = plan_external_trades(X, j_hist, weights, fee, alpha, warm)
        seconds = time.perf_counter() - start
        x = float(plan[0]) if n > 1 else X

        # 4. Execute, charge costs, update inventory and impact history.
        J = remaining_impact(t, G)
        g = math.copysign(alpha * math.sqrt(abs(x)), x) if x != 0 else 0.0
        fee_c = abs(x) * fee / 100
        current = x * g / 100
        old = x * J / 100
        inventory += x
        G.append(g)

        scheduled = [piece for piece in scenario.orders_by_interval[t]]
        B = math.fsum(float(p.quantity) for p in scheduled if p.side is OrderSide.BUY)
        S = math.fsum(float(p.quantity) for p in scheduled if p.side is OrderSide.SELL)
        buckets.append(
            dict(
                bucket=t + 1,
                scheduled_buy_shares=B,
                scheduled_sell_shares=S,
                filled_buy_shares=buy_total,
                filled_sell_shares=sell_total,
                matched_shares_one_side=matched,
                external_buy_shares=max(x, 0.0),
                external_sell_shares=max(-x, 0.0),
                desk_inventory_end=inventory,
                new_impact=g,
                old_impact=J,
                reference_value_dollars=(B + S) * reference_price,
                fee_dollars=fee_c,
                current_impact_cost_dollars=current,
                old_impact_cost_dollars=old,
                total_cost_dollars=fee_c + current + old,
                solve_seconds=seconds,
                solver_status=status,
            )
        )

    if any(left != 0 for left in remaining.values()):
        raise AssertionError("Some orders were not completely filled")
    if not math.isclose(inventory, 0.0, abs_tol=1e-6):
        raise AssertionError(f"Desk inventory not flat at the close: {inventory}")

    # Allocate the daily desk cost to desk-filled shares (provisional rule).
    totals = {k: math.fsum(b[k] for b in buckets) for k in COST_FIELDS}
    desk_total = math.fsum(f["desk"] for f in fills)
    basis = "desk" if desk_total > 0 else "all"
    denom = desk_total if desk_total > 0 else math.fsum(float(f["quantity"]) for f in fills)
    trades = []
    for f in fills:
        o = f["order"]
        weight = (f["desk"] if basis == "desk" else float(f["quantity"])) / denom if denom > 0 else 0.0
        row = dict(
            bucket=f["bucket"],
            pod_id=o.pod_id,
            trader_type=o.pod_id.split("-")[0],
            side=o.side.value,
            quantity=f["quantity"],
            matched_quantity=f["matched"],
            desk_filled_quantity=f["desk"],
            original_order_id=o.order_id,
            arrival_bucket=o.arrival + 1,
            deadline_bucket=o.deadline + 1,
        )
        for k in COST_FIELDS:
            row[k] = totals[k] * weight
        trades.append(row)

    # Every share is delivered, and the desk's trades net to trader demand.
    gross = math.fsum(float(o.quantity) for o in orders)
    delivered = math.fsum(float(f["quantity"]) for f in fills)
    if not math.isclose(gross, delivered, rel_tol=1e-12, abs_tol=1e-9):
        raise AssertionError("Delivered shares do not reconcile")

    return buckets, trades
