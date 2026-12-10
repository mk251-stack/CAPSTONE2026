# P3 Rolling-Horizon Optimization

Branch: `model-3`. It is built on `feature/p2-schedule-netting` with
`p1-direct-routing` merged in, because P2 imports P1 (see `docs/P2_HANDOFF.md`).

Model: Maria Rosario's *Optimization Model at Time Interval t* (CAPSTONE Opt
Summary 3). The notation matches that summary. In the code, intervals are
numbered 0 to 77; buckets in the outputs are numbered 1 to 78.

## What P3 does

P3 uses the same input days as P1 and P2 (`generate_schedule(seed, cv)`).
`run_p3` rebuilds each original order from its scheduled pieces:

- arrival a_k is the first piece's interval
- deadline d_k is the last interval of the execution window
- quantity q_k is the sum of the pieces

An order becomes visible only in the interval it arrives. At every interval t
the desk:

1. Receives the new orders and updates the order book.
2. Fills orders through internal matching m or direct desk fills f. Neither
   has a fee or an impact.
3. Solves the model over tau = t, ..., 78 using only orders that have already
   arrived.
4. Executes only x_t, charges its cost, and updates inventory and the impact
   history G.
5. Moves on to t + 1.

Costs are the same as in P1 and P2, in cents converted to dollars:
fee f|x|, current impact x·G(x) with G = alpha·sign(x)·sqrt|x|, and old impact
x·J, where J comes from `remaining_impact` (lag weights 5/6, ..., 1/6).
FEE, ALPHA and `remaining_impact` are read from `p1_baseline` when the code
runs, so `experiments/p2_sensitivity.py` also changes them for P3.

## How each interval's problem is solved

The objective depends only on the x path. Constraint C says that matching
leaves inventory unchanged and that f only enters through its net effect. The
model also lets inventory be negative. Because of both, every fill schedule
that meets the deadlines (constraints A and B) works with every x path.
Constraint D then becomes a single equation:

    sum_{tau=t}^{78} x_tau = (unfilled buys - unfilled sells of known orders) - I

The problem is therefore solved exactly in x. The plan includes in-horizon
memory: a trade planned for one interval raises J for the trades planned
after it. Substituting x = z|z| makes every term continuously differentiable.
One z is eliminated through the constraint. L-BFGS-B then runs from two
starts, the even split and the previous interval's plan, and the better result
is kept.

The cross terms between intervals make the problem nonconvex, so each solution
is a local optimum. It is never worse than splitting X evenly.
`solver_status` is `optimal` when the solver converged and `ok` otherwise.
One day takes about 1–2 seconds.

**Fill rule.** This choice does not change cost. By default every order is
filled in full in the interval it arrives (`fill="arrival"`): new opposite
orders are matched first and the rest is filled from inventory.
`run_p3(scenario, fill="schedule")` instead fills on P1/P2's even schedule.
Both rules give the same trades and cost, up to rounding.

**Cost allocation (provisional, like P2's).** Each cost component of the day
is charged to desk-filled shares in proportion to their size. Internally
matched shares pay nothing. The allocation never changes P3's total cost.

## Files

| Path | What it is |
|---|---|
| `src/strategies/p3_optimization.py` | `run_p3(scenario, reference_price=100.0, fill="arrival")` and the planner `plan_external_trades` |
| `experiments/p3_experiments.py` | Registers P2 and P3 with the P1 runner without editing it |
| `tests/test_p3_optimization.py` | Planner optimality, worked example, deadlines, no lookahead, fill-rule invariance, parameter patching |
| `results/tables/p1_p2_p3_comparison/` | Summary of the 100-day run below |

Bucket fields also include `desk_inventory_end`, `solve_seconds` and
`solver_status`. Trade fields also include `original_order_id`,
`arrival_bucket` and `deadline_bucket`. These switch on the P3 figures in
`experiments/p2_analysis.py`.

## Results (seeds 1–100 per case, identical days for all models)

| Case | P1 $/day | P2 $/day | P3 $/day | P3 savings over P2, $/day (95% CI) | Days P3 cheaper than P2 |
|---|---:|---:|---:|---:|---:|
| baseline (CV 0.5) | 4,248.69 | 2,858.19 | 1,072.73 | 1,785.46 (1,678.41–1,892.52), 62.5% | 100% |
| cv_low (CV 0.25) | 4,043.48 | 2,624.15 | 1,012.17 | 1,611.98 (1,526.24–1,697.72), 61.4% | 100% |
| cv_high (CV 1.0) | 4,954.10 | 3,752.09 | 1,310.72 | 2,441.37 (2,244.74–2,638.00), 65.1% | 100% |

Mean external shares per day, baseline case: P1 411,043; P2 132,178;
P3 81,337. All accounting checks passed, with no failed days.

Re-run (about 7 minutes for 100 days per case):

```bash
python -m pytest -q
python -m experiments.p3_experiments --replications 100 --sensitivity-days 100 \
    --output results/tables/p1_p2_p3_comparison
python -m experiments.p2_analysis --input results/tables/p1_p2_p3_comparison \
    --policies P1 P2 P3 --baseline P2 --runner P3=src.strategies.p3_optimization:run_p3
```

## Points for the team

1. **Inventory is not bounded.** The model lets the desk hold any position, so
   deadlines never restrict the x path; they only govern when traders receive
   shares. In the runs, peak absolute inventory is often 30,000–55,000 shares.
   An inventory limit, or a cost for holding inventory, would make the
   deadlines bind.
2. **The optimum pulses and trades against its own impact.** Seed 1 is
   typical. The desk makes one large trade in the direction it needs about
   every six intervals, just after the previous trade's five-interval impact
   memory has expired, so those trades pay almost no old impact J. In the
   intervals between them it makes small trades in the opposite direction,
   which earn the remaining J (selling while J > 0 lowers cost). On seeds
   1–10, about two thirds of the re-solves start with a trade against the net
   need. The cost function is the same one P1 and P2 use, so the savings are
   real within the model. Part of them comes from exploiting the
   finite-memory impact rule, a known feature of transient-impact models.
   Ruling this out would need x to keep the sign of the net need, or a
   smoother decay of impact.
3. **Locally optimal.** The per-interval problem is nonconvex. A global solver
   could lower P3's cost a little further, but not raise it.
