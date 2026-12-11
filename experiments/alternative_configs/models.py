"""Experimental variants for the four P1/P2/P3 comparison configurations.

This module intentionally leaves ``src/strategies`` untouched. It imports the
reference P1/P2/P3 code and provides separate constrained P3 planners plus a
Configuration 4 impact-cost adapter.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from decimal import Decimal

import numpy as np
from scipy.optimize import minimize

from src.simulation import OrderSide
from src.strategies import p1_baseline, p2_netting, p3_optimization
from src.strategies.p1_baseline import generate_schedule, run_p1
from src.strategies.p3_optimization import original_orders

FEE = p1_baseline.FEE
ALPHA = p1_baseline.ALPHA
N_INTERVALS = p1_baseline.T
WEIGHTS = p3_optimization.memory_weights(p1_baseline.remaining_impact, N_INTERVALS)


def _lagged(z, weights=WEIGHTS):
    out = np.zeros_like(z)
    for h, w in enumerate(weights, start=1):
        if h < len(z):
            out[h:] += w * z[:-h]
    return out


def _leading(v, weights=WEIGHTS):
    out = np.zeros_like(v)
    for h, w in enumerate(weights, start=1):
        if h < len(v):
            out[:-h] += w * v[h:]
    return out


def _objective_and_gradient(z, j_hist, fee=FEE, alpha=ALPHA, absolute_impact=False):
    """P3 planning objective in signed-square-root coordinates, in cents."""
    a = z * np.abs(z)
    lag = _lagged(z)
    combined = j_hist + alpha * z + alpha * lag
    if not absolute_impact:
        value = np.sum(fee * z * z + a * combined)
        grad = 2 * fee * z + 2 * np.abs(z) * combined + alpha * a + alpha * _leading(a)
        return float(value), grad
    # C4: |x * (G + J)|, with G + J = historical + own/current + planned
    # recent impacts. This is intentionally not |xG| + |xJ|.
    value = np.sum(fee * z * z + np.abs(a * combined))
    s = np.sign(a * combined)
    grad = 2 * fee * z + 2 * np.abs(z) * combined * s
    grad += alpha * a * s + alpha * _leading(a * s)
    return float(value), grad


def _solve_plan(X, j_hist, *, no_speculation=False, inventory_floor=None,
                absolute_impact=False, warm=None):
    """Solve an analysis variant of P3's rolling plan.

    `inventory_floor[k]` is the inventory before external trades from the
    current decision through bucket k; cumulative x must keep inventory >= 0.
    In no-speculation mode each planned x is constrained to sign(X), while its
    timing remains free. SLSQP solutions are local, not global.
    """
    n = len(j_hist)
    if n == 1:
        x = np.array([float(X)])
        if no_speculation and inventory_floor is not None and inventory_floor[0] + x[0] < -1e-7:
            raise RuntimeError("No feasible nonnegative-inventory final trade")
        return x, "optimal", 1, float(p3_optimization.plan_objective(
            x, j_hist, WEIGHTS, FEE, ALPHA))
    if abs(X) < 1e-10:
        x = np.zeros(n)
        if inventory_floor is not None and np.min(inventory_floor) < -1e-7:
            raise RuntimeError("Known order fills violate nonnegative inventory before external action")
        return x, "optimal", 0, 0.0

    j_hist = np.asarray(j_hist, dtype=float)
    # Normalize share-scale variables and constraints. Without this scaling,
    # SLSQP can lose feasibility at large inventory levels and return a
    # numerically feasible but economically absurd round trip.
    floor_raw = np.asarray(inventory_floor, dtype=float) if inventory_floor is not None else np.zeros(n)
    qscale = max(abs(X), float(np.max(np.abs(floor_raw))), 1.0)
    qroot = math.sqrt(qscale)
    cost_scale = max(qscale * FEE, qscale ** 1.5 * ALPHA,
                     qscale * float(np.max(np.abs(j_hist))) if len(j_hist) else 0.0, 1.0)
    sgn = 1.0 if X > 0 else -1.0
    target = float(X) / qscale

    def eq(u):
        return np.sum(u * np.abs(u)) - target

    def eq_jac(u):
        return 2 * np.abs(u)

    constraints = [{"type": "eq", "fun": eq, "jac": eq_jac}]
    if inventory_floor is not None:
        floor = floor_raw / qscale
        tri = np.tril(np.ones((n, n)))
        constraints.append({
            "type": "ineq",
            "fun": lambda u: floor + np.cumsum(u * np.abs(u)),
            "jac": lambda u: tri * (2 * np.abs(u))[None, :],
        })
    bounds = [(0.0, None)] * n if no_speculation and sgn > 0 else (
        [(None, 0.0)] * n if no_speculation else [(None, None)] * n)

    starts = [np.full(n, math.copysign(math.sqrt(abs(X) / (n * qscale)), X))]
    if warm is not None and len(warm) == n:
        starts.append(np.sign(X) * np.sqrt(np.abs(warm) / qscale))
    if inventory_floor is not None:
        # Construct a feasible external path by covering every prefix deficit,
        # then put the residual terminal trade at the final feasible interval.
        x0 = np.zeros(n)
        cum = 0.0
        for k in range(n - 1):
            need = max(0.0, -float(inventory_floor[k]) - cum)
            if need > 0:
                x0[k] += need
                cum += need
        x0[-1] += X - float(x0.sum())
        starts.insert(0, np.sign(x0) * np.sqrt(np.abs(x0) / qscale))
    # SLSQP can use a violated start, but starts must satisfy direction bounds.
    if no_speculation:
        starts = [sgn * np.sqrt(np.abs(u * np.abs(u))) for u in starts]

    # Keep the best feasible starting path as a safety floor. SLSQP can return
    # a constraint-feasible point after hitting its iteration limit whose
    # objective is much worse than its starting plan (especially when the
    # inventory-floor constraints are active). Never discard a known feasible
    # plan just because that local search failed to improve it.
    best = None
    for u0 in starts:
        x0 = qscale * np.asarray(u0) * np.abs(u0)
        feasible0 = abs(float(x0.sum()) - X) <= 2e-4 * max(abs(X), 1.0)
        if no_speculation:
            feasible0 = feasible0 and bool(np.all(x0 * X >= -1e-7))
        if inventory_floor is not None:
            feasible0 = feasible0 and bool(np.min(floor_raw + np.cumsum(x0)) >= -2e-4)
        if feasible0:
            objective0 = float(_objective_and_gradient(
                np.sqrt(np.abs(x0)) * np.sign(x0), j_hist,
                absolute_impact=absolute_impact)[0])
            if best is None or objective0 < best[0]:
                best = (objective0, x0, "feasible_start")
    total_iterations = 0
    statuses = []
    for u0 in starts:
        res = minimize(
            lambda u: _objective_and_gradient(qroot*u, j_hist, absolute_impact=absolute_impact)[0] / cost_scale,
            u0,
            jac=lambda u: _objective_and_gradient(qroot*u, j_hist, absolute_impact=absolute_impact)[1] * qroot / cost_scale,
            method="SLSQP", bounds=bounds, constraints=constraints,
            options={"maxiter": 700, "ftol": 2e-9, "disp": False},
        )
        total_iterations += int(getattr(res, "nit", 0))
        statuses.append(bool(res.success))
        u = np.asarray(res.x, dtype=float)
        x = qscale * u * np.abs(u)
        feasible = abs(float(x.sum()) - X) <= 2e-4 * max(abs(X), 1.0)
        if no_speculation:
            feasible = feasible and bool(np.all(x * X >= -1e-7))
        if inventory_floor is not None:
            feasible = feasible and bool(np.min(np.asarray(inventory_floor) + np.cumsum(x)) >= -2e-4)
        if not feasible:
            continue
        objective = float(_objective_and_gradient(qroot*u, j_hist, absolute_impact=absolute_impact)[0])
        if best is None or objective < best[0]:
            best = (objective, x, "local_converged" if res.success else "feasible_local_candidate")

    if best is None:
        # Feasible fallback preserves terminal inventory; report status clearly.
        if inventory_floor is not None:
            x = np.zeros(n)
            cum = 0.0
            for k in range(n - 1):
                need = max(0.0, -float(inventory_floor[k]) - cum)
                if need > 0:
                    x[k] += need
                    cum += need
            x[-1] += X - float(x.sum())
        elif no_speculation:
            x = np.full(n, X / n)
        else:
            x = np.full(n, X / n)
        if no_speculation and np.any(x * X < -1e-7):
            x = np.full(n, X / n)
        status = "feasible_fallback"
    else:
        x = best[1]
        # This indicates local solver termination for the chosen candidate;
        # it does not claim global optimality.
        status = best[2]
    return x, status, total_iterations, float(best[0] if best else math.nan)


def run_p3_variant(scenario, *, fill="schedule", no_speculation=False,
                   nonnegative_inventory=False, absolute_impact=False):
    """Run separate P3 variant, returning reference-compatible bucket/trade rows."""
    if fill not in ("arrival", "schedule"):
        raise ValueError("fill must be arrival or schedule")
    T = len(scenario.orders_by_interval)
    orders = original_orders(scenario)
    arriving = defaultdict(list)
    for o in orders:
        arriving[o.arrival].append(o)
    remaining, known = {}, {}
    inventory = 0.0
    impacts, buckets, fills = [], [], []
    previous_plan = None
    for t in range(T):
        for o in arriving.get(t, ()):
            known[o.order_id] = o
            remaining[o.order_id] = o.quantity
        due = {}
        for oid, left in remaining.items():
            if left <= 0:
                continue
            o = known[oid]
            q = left if fill == "arrival" else min(left, o.pieces.get(t, Decimal(0)))
            if t == o.deadline:
                q = left
            if q > 0:
                due[oid] = q
        buy = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.BUY)
        sell = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.SELL)
        matched = min(buy, sell)
        for oid, q in due.items():
            o = known[oid]
            side_total = buy if o.side is OrderSide.BUY else sell
            m = float(q) * matched / side_total if side_total else 0.0
            fills.append({"order": o, "bucket": t + 1, "quantity": q, "matched": m, "desk": float(q) - m})
            remaining[oid] -= q
        inventory_pre_fill = inventory
        inventory += sell - buy
        outstanding = math.fsum(float(left) if known[oid].side is OrderSide.BUY else -float(left)
                                 for oid, left in remaining.items())
        X = outstanding - inventory
        n = T - t
        j_hist = np.array([math.fsum(w * impacts[tau - h]
                          for h, w in enumerate(WEIGHTS, start=1) if 0 <= tau - h < t)
                          for tau in range(t, T)])
        inv_floor = None
        if nonnegative_inventory:
            # Known schedule fills in future buckets change desk inventory by sells - buys.
            floor = np.full(n, inventory, dtype=float)
            running = inventory
            for k, tau in enumerate(range(t + 1, T)):
                future_buy = math.fsum(float(left) if known[oid].side is OrderSide.BUY else 0.0
                                       for oid, left in remaining.items()
                                       for left in [min(left, known[oid].pieces.get(tau, Decimal(0)))])
                future_sell = math.fsum(float(left) if known[oid].side is OrderSide.SELL else 0.0
                                        for oid, left in remaining.items()
                                        for left in [min(left, known[oid].pieces.get(tau, Decimal(0)))])
                running += future_sell - future_buy
                floor[k + 1] = running
            inv_floor = floor
        warm = None
        if previous_plan is not None and len(previous_plan) == n + 1:
            warm = previous_plan[1:]
        tic = time.perf_counter()
        plan, status, nit, _ = _solve_plan(X, j_hist, no_speculation=no_speculation,
            inventory_floor=inv_floor, absolute_impact=absolute_impact, warm=warm)
        solve_seconds = time.perf_counter() - tic
        previous_plan = plan
        x = float(plan[0])
        J = p1_baseline.remaining_impact(t, impacts)
        g = math.copysign(ALPHA * math.sqrt(abs(x)), x) if x else 0.0
        fee_c = abs(x) * FEE / 100
        current = x * g / 100
        historical = x * J / 100
        total_impact = x * (g + J) / 100
        impact_penalty = abs(total_impact)
        inventory += x
        if nonnegative_inventory and inventory < -3e-4:
            raise AssertionError(f"Nonnegative inventory violated at bucket {t+1}: {inventory}")
        impacts.append(g)
        scheduled = scenario.orders_by_interval[t]
        B = math.fsum(float(o.quantity) for o in scheduled if o.side is OrderSide.BUY)
        S = math.fsum(float(o.quantity) for o in scheduled if o.side is OrderSide.SELL)
        buckets.append(dict(bucket=t+1, scheduled_buy_shares=B, scheduled_sell_shares=S,
            filled_buy_shares=buy, filled_sell_shares=sell, matched_shares_one_side=matched,
            external_buy_shares=max(x, 0.0), external_sell_shares=max(-x, 0.0),
            desk_inventory_start=inventory_pre_fill, desk_inventory_end=inventory, known_net_need=X,
            new_impact=g, old_impact=J, combined_impact_cents=g+J,
            reference_value_dollars=(B+S)*100.0, fee_dollars=fee_c,
            current_impact_cost_dollars=current, old_impact_cost_dollars=historical,
            signed_impact_cost_dollars=total_impact, absolute_total_impact_penalty_dollars=impact_penalty,
            total_cost_dollars=fee_c+(impact_penalty if absolute_impact else total_impact),
            solve_seconds=solve_seconds, solver_status=status, solver_iterations=nit,
            external_trade_x=x, inventory_after_order_fills=inventory-x,
            speculative_shares=(abs(x) if no_speculation is False and x*X < -1e-8 else 0.0),
            opposite_need=(bool(x*X < -1e-8)),
            nonnegative_inventory=nonnegative_inventory))
    if any(v != 0 for v in remaining.values()):
        raise AssertionError("Unfilled P3 orders at close")
    if abs(inventory) > 5e-4:
        raise AssertionError(f"P3 terminal inventory nonzero: {inventory}")
    totals = {key: math.fsum(row[key] for row in buckets) for key in
              ("fee_dollars", "current_impact_cost_dollars", "old_impact_cost_dollars",
               "total_cost_dollars", "signed_impact_cost_dollars",
               "absolute_total_impact_penalty_dollars")}
    desk_total = math.fsum(f["desk"] for f in fills)
    denom = desk_total if desk_total > 0 else math.fsum(float(f["quantity"]) for f in fills)
    trades = []
    for f in fills:
        o = f["order"]
        w = (f["desk"] if desk_total > 0 else float(f["quantity"])) / denom if denom else 0.0
        trades.append(dict(bucket=f["bucket"], pod_id=o.pod_id, trader_type=o.pod_id.split("-")[0],
            side=o.side.value, quantity=f["quantity"], matched_quantity=f["matched"],
            desk_filled_quantity=f["desk"], original_order_id=o.order_id,
            arrival_bucket=o.arrival+1, deadline_bucket=o.deadline+1,
            **{k: v*w for k,v in totals.items()}))
    return buckets, trades

def run_p2_carry_heuristic(scenario, reference_price=100.0, *, fill="schedule",
                          nonnegative_inventory=False, no_speculation=False,
                          absolute_impact=False):
    """P2 same-interval matching with equal-split external execution and carry.

    P2's original ``run_p2`` immediately executes the per-bucket residual and
    therefore fixes inventory at zero. To compare P2 and P3 with the same
    inventory permissions, this experimental variant preserves same-bucket
    internal matching, but spreads the currently known signed net execution
    need evenly across the remaining intervals. Its target is terminal flat;
    C1/C3/C4 have no intermediate inventory cap. C2 floors inventory at zero
    by buying any shortfall immediately. This is a deterministic heuristic,
    not an optimizer; C4 changes its scored cost but not its trade choices.
    """
    if not math.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")
    if fill != "schedule":
        raise ValueError("The experimental P2 carry heuristic uses schedule fill")

    T = len(scenario.orders_by_interval)
    orders = original_orders(scenario)
    arriving = defaultdict(list)
    for order in orders:
        arriving[order.arrival].append(order)
    known, remaining = {}, {}
    inventory = 0.0
    impacts, buckets, trades = [], [], []

    for t in range(T):
        for order in arriving.get(t, ()):
            known[order.order_id] = order
            remaining[order.order_id] = order.quantity

        due = {}
        for oid, left in remaining.items():
            if left <= 0:
                continue
            order = known[oid]
            quantity = min(left, order.pieces.get(t, Decimal(0)))
            if t == order.deadline:
                quantity = left
            if quantity > 0:
                due[oid] = quantity

        buy = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.BUY)
        sell = math.fsum(float(q) for oid, q in due.items() if known[oid].side is OrderSide.SELL)
        matched = min(buy, sell)
        inventory_start = inventory
        inventory_after_fills = inventory_start + sell - buy
        for oid, quantity in due.items():
            remaining[oid] -= quantity

        outstanding = math.fsum(
            float(left) if known[oid].side is OrderSide.BUY else -float(left)
            for oid, left in remaining.items()
        )
        known_net_need = outstanding - inventory_after_fills
        n_remaining = T - t
        external_x = known_net_need / n_remaining
        if nonnegative_inventory:
            external_x = max(external_x, -inventory_after_fills)
        if no_speculation and external_x * known_net_need < -1e-7:
            raise AssertionError("Equal-split P2 heuristic produced an opposite-need trade")

        if t == T - 1:
            # All remaining known orders are due now; force exact terminal flatness.
            external_x = -inventory_after_fills
        inventory = inventory_after_fills + external_x
        if abs(inventory) < 1e-9:
            inventory = 0.0
        if nonnegative_inventory and inventory < -3e-4:
            raise AssertionError(f"P2 nonnegative inventory violated at bucket {t+1}: {inventory}")

        J = p1_baseline.remaining_impact(t, impacts)
        g = p2_netting.signed_impact(external_x)
        fee = abs(external_x) * FEE / 100
        current = external_x * g / 100
        historical = external_x * J / 100
        signed_impact = current + historical
        abs_penalty = abs(signed_impact)
        total = fee + (abs_penalty if absolute_impact else signed_impact)
        impacts.append(g)

        slot = scenario.orders_by_interval[t]
        scheduled_buy = math.fsum(float(o.quantity) for o in slot if o.side is OrderSide.BUY)
        scheduled_sell = math.fsum(float(o.quantity) for o in slot if o.side is OrderSide.SELL)
        buckets.append(dict(
            bucket=t+1, scheduled_buy_shares=scheduled_buy, scheduled_sell_shares=scheduled_sell,
            filled_buy_shares=buy, filled_sell_shares=sell, matched_shares_one_side=matched,
            external_buy_shares=max(external_x, 0.0), external_sell_shares=max(-external_x, 0.0),
            desk_inventory_start=inventory_start, desk_inventory_end=inventory,
            inventory_after_order_fills=inventory_after_fills, known_net_need=known_net_need,
            new_impact=g, old_impact=J, combined_impact_cents=g+J,
            reference_value_dollars=(scheduled_buy+scheduled_sell)*reference_price,
            fee_dollars=fee, current_impact_cost_dollars=current,
            old_impact_cost_dollars=historical, signed_impact_cost_dollars=signed_impact,
            absolute_total_impact_penalty_dollars=abs_penalty, total_cost_dollars=total,
            solve_seconds=0.0, solver_status="equal_split_heuristic", solver_iterations=0,
            external_trade_x=external_x, speculative_shares=(abs(external_x)
                if external_x*known_net_need < -1e-8 else 0.0),
            opposite_need=bool(external_x*known_net_need < -1e-8),
            nonnegative_inventory=nonnegative_inventory,
        ))

    if any(left != 0 for left in remaining.values()):
        raise AssertionError("P2 carry heuristic left scheduled orders unfilled")
    if abs(inventory) > 5e-4:
        raise AssertionError(f"P2 carry heuristic terminal inventory nonzero: {inventory}")

    return buckets, trades
