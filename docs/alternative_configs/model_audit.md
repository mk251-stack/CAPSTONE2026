# Model and experiment audit

This note defines the comparison implemented by the four configuration experiments. The reference source files under `src/strategies/` remain unchanged. The experiment code under `experiments/alternative_configs/` implements separate variants.

## Common inventory and impact conventions

External buys are positive and sells are negative. After current scheduled customer fills and the desk's external action,

```text
I_t = I_(t-1) - filled_buy_t + filled_sell_t + x_t
```

P2 and P3 use the same current external impact and fee equations: `G_t = alpha * sign(x_t) * sqrt(|x_t|)` cents/share and `fee_t = f*|x_t|/100` dollars. Signed historical impact is `J_t = sum_h ((6-h)/6) G_(t-h)` for the five lags. Signed cost is `fee_t + x_t*(G_t+J_t)/100`. Initial and terminal inventory are zero. No model includes a holding-risk penalty or mark-to-market P&L.

The current known signed net need at a decision is

```text
X_t = outstanding known buy quantity - outstanding known sell quantity
      - inventory after current scheduled customer fills
```

Orders are revealed at their arrival time and filled on scheduled pieces by deadline in the primary P2/P3 comparison. Opposing orders filled in one interval are matched internally in both policies.

## P1 direct routing

`src/strategies/p1_baseline.py::run_p1` is unchanged in all four configurations. It externally executes the scheduled pieces in their assigned interval and has no desk inventory carry or internal matching. It keeps the source impact calculations, including current and historical impact.

**PDF discrepancy:** the supplied Baseline Model PDF describes a fees-only P1 pseudocode, but the checked-in P1 implementation also calculates current and historical impact. This experiment preserves the requested source P1 behavior; P1 results reproduce the code rather than the fees-only pseudocode literally.

## P2 reference implementation and experimental carry heuristic

The source `src/strategies/p2_netting.py::run_p2` combines the scheduled orders in each interval, internally matches `min(B_t,S_t)`, and sends the residual `x_t=B_t-S_t` externally immediately. It sets desk inventory to zero after every interval. This is the source reference, not the P2 policy used in the four matched-assumption experiments.

For the experiment, a separate **P2 equal-split carry heuristic** extends same-interval netting with a simple execution schedule:

```text
X_t = outstanding known signed order quantity - inventory after current fills
x_t = X_t / N_t, where N_t is the number of intervals remaining
I_T = 0, enforced by x_T = -inventory after final customer fills
```

After each new order arrival or scheduled fill, the known need is recomputed and the external trade is split evenly over the remaining intervals. Thus P2 can carry positive or negative inventory between intervals while remaining deterministic and need-aligned. It preserves P2's same-interval matching mechanism but adds the stated equal-split carry rule; it is not claimed to be identical to source P2. P2 does not optimize the cost objective.

The original `run_p2` source policy remains unchanged. Its prior output is regenerated separately as `results/tables/alternative_configs/p2_source_reference_daily.csv` so the old immediate-execution baseline is not confused with the experimental heuristic.

## P3 rolling optimizer

`src/strategies/p3_optimization.py::run_p3` is unchanged as reference code. Separate experimental P3 variants are in `models.py`. P3 uses the same scheduled customer fills, inventory convention, known orders, deadlines, terminal flatness, and impact memory as experimental P2. At each interval it optimizes remaining external trades using current order knowledge and impact history, applies the first trade, then re-optimizes after later arrivals.

The P3 objective is nonconvex. Constrained variants use scaled multi-start SLSQP and retain the best feasible starting plan if local search does not improve it. Solver success and feasibility do not establish a global optimum.

## Configuration matrix

| Configuration | P1 | Experimental P2 | Experimental P3 | Shared inventory/trading assumptions |
|---|---|---|---|---|
| C1: unrestricted reference | Unchanged | Equal-split carry | Rolling optimizer | Signed inventory; terminal flat; no sign restriction |
| C2: nonnegative | Unchanged | Same equal-split rule with purchases to enforce `I_t >= 0` | Same optimizer with `I_t >= 0` feasibility constraint | Nonnegative inventory after every interval; terminal flat; no no-speculation rule |
| C3: no speculation | Unchanged | Same equal-split rule | Same optimizer with each planned trade constrained to the current `sign(X_t)` | Signed inventory; terminal flat; every external trade is consistent with known current net need |
| C4: no speculation + absolute impact | Unchanged | Same equal-split decisions, absolute objective used only for scoring | Same no-speculation optimizer with absolute combined-impact objective | Signed inventory; terminal flat; same sign rule; same absolute-impact cost formula |

### C1 execution-fill companion

The exact source P3 implementation can use arrival-fill. The experiment keeps that C1 arrival-fill P3 row as a source-reproduction reference. Since experimental P2 fills scheduled pieces by deadline, `C1_schedule` runs P3 with the same scheduled fills and is the primary C1 P2/P3 policy comparison. The overall notebook uses P1/P2 rows from C1 plus the schedule-fill P3 companion. It does not mix the arrival-fill row into that matched comparison.

### C2 nonnegative inventory

The exact same endpoint inventory convention and feasibility check apply to P2 and P3: `I_t` after the external action must be nonnegative. P2 buys enough to remove any deficit created by current fills; P3 constrains each planned inventory prefix to remain nonnegative. No upper inventory cap or no-speculation restriction is added. Both policies close flat.

### C3 no-speculation rule

An external trade is flagged as opposite-need if `x_t * X_t < 0`. In C3/C4 P3 constrains each planned trade to the sign of the current known net need while preserving its ability to choose the timing of that need over remaining intervals. P2's equal-split rule already sets `x_t=X_t/N_t`, so the no-speculation condition is mathematically redundant for P2. It is applied and checked in outputs; it does not remove P2 execution flexibility or change its schedule.

This sign check is a diagnostic policy restriction, not a claim that every counter-direction trade is inappropriate. A trade against currently known need can represent a legitimate inventory decision under other models. Here, inventory has no independent holding-risk penalty, so the experiments test the specific known-need sign rule requested.

### C4 absolute combined-impact cost

P2 and P3 use

```text
C_impact,t = |x_t * (G_t + J_t)| / 100
total cost = fee_t + C_impact,t
```

The current and historical impact states remain signed, and the same five-lag decay remains in place. Signed current/historical cost columns are diagnostics and need not add to the C4 absolute penalty. P3 uses this objective to choose its timing. P2's equal-split decisions do not depend on costs, so C4 changes its reported objective value but not its executions.

## Common experiment inputs and audit outputs

The comparison uses the same 100 generated scenarios (seeds 1–100), trader attributes, zero initial inventory, 78 five-minute intervals, deadlines, $100 reference price, $0.30/share fee, impact parameter `alpha=0.02`, and five-lag memory weights for every policy/configuration. P1 and P3 outputs are retained when only P2 is recomputed, with scenario fingerprints checked against regenerated inputs.

`run_experiment.py` is the complete reproducible run. `recompute_p2_variants.py` can replace only the P2 rows after a P2-only change while retaining P1/P3 rows with matching fingerprints. `postprocess_validate.py` checks inventory conservation and continuity, common scenarios, order completion, terminal inventory, configuration constraints, daily/interval cost reconciliation, and paired differences. The notebooks include cost components, inventory paths/exposure, external buys/sells/net/gross volume, and current/historical impact-state and cost diagnostics.
