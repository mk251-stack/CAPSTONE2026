# Model and experiment audit

This note defines the four-configuration comparison. P1 and P2 run the original source code in `src/strategies/` unchanged. Only P3 changes between configurations; its constrained variants live in `experiments/alternative_configs/models.py`.

## Common inventory and impact conventions

Exchange buys are positive and sells negative. After the interval's scheduled customer fills and the desk's exchange trade,

```text
I_t = I_(t-1) - filled_buy_t + filled_sell_t + x_t
```

P2 and P3 charge `G_t = alpha * sign(x_t) * sqrt(|x_t|)` cents/share for the current trade and `fee_t = f*|x_t|/100` dollars, with `f = 0.3` cents/share and `alpha = 0.02`. Historical impact is `J_t = sum_{h=1..5} ((6-h)/6) G_(t-h)`. The signed interval cost is `fee_t + x_t*(G_t+J_t)/100` dollars. Initial and terminal inventory are zero. No model has a holding-risk penalty or mark-to-market P&L.

The desk's known signed net execution need when it decides `x_t` is

```text
X_t = outstanding known buys - outstanding known sells - inventory after this interval's fills
```

All three policies fill each order on the same scheduled pieces by its deadline, so the same customer flow arrives at the desk in every interval.

## P1 direct routing

`src/strategies/p1_baseline.py::run_p1`, unchanged and identical in all four configurations. Every scheduled piece goes to the exchange in its interval; no internal matching and no inventory. Each trader's piece pays `alpha*q^1.5` current impact. The impact the interval leaves behind is `G_t = alpha*(sqrt(B_t) - sqrt(S_t))`, from gross buys and gross sells.

**PDF discrepancy:** the supplied Baseline Model PDF shows fees-only P1 pseudocode; the checked-in P1 also charges current and historical impact. The code is kept as is.

## P2 same-interval netting

`src/strategies/p2_netting.py::run_p2`, unchanged in all four configurations and wrapped by `models.run_p2_netting` only to add diagnostic columns. In each interval the desk matches `min(B_t, S_t)` internally and sends the residual `x_t = B_t - S_t` to the exchange, so `I_t = 0` after every interval. P2 never carries inventory and has no execution heuristic.

- **C2:** `I_t >= 0` holds automatically because `I_t = 0`.
- **C3:** P2's known need in interval t is exactly `B_t - S_t`, and it trades exactly that, so it can never trade against its need. The rule is redundant.
- **C4:** only the reported impact cost changes, to `|x_t(G_t+J_t)|/100`. The trades are identical to C1-C3.

The validation checks that P2 has zero inventory in every interval, that its trades and impact states are identical in C1-C4, and that its C1 mean costs equal the saved 100-day source baseline in `results/tables/p1_p2_p3_comparison/summary.csv`.

## P3 rolling optimizer

At every interval P3 plans the remaining exchange trades that deliver its known net need `X_t` by the close, minimising fees plus impact given the impact memory it has already created, executes the first trade, and re-plans after new arrivals. It may carry inventory between intervals.

| Configuration | P3 implementation | P3 rule |
|---|---|---|
| C1 original | `src/strategies/p3_optimization.py::run_p3(fill="schedule")`, L-BFGS-B | Signed inventory, unrestricted exchange trades |
| C2 nonnegative | `models.run_p3_variant(nonnegative_inventory=True)`, SLSQP | Every planned inventory prefix `>= 0` |
| C3 no speculation | `models.run_p3_variant(no_speculation=True)`, SLSQP | Every planned trade has the sign of `X_t` (`x_t*X_t >= 0`), so no trade increases the imbalance |
| C4 no speculation + absolute impact | `models.run_p3_variant(no_speculation=True, absolute_impact=True)`, SLSQP | C3 rule, and the objective charges `|x_t(G_t+J_t)|/100` |

The source P3 with arrival fills is also run once (`C1_arrival_ref`) to check reproduction of the saved P3 baseline; it is not used in any comparison.

The P3 objective is nonconvex. C2-C4 use scaled multi-start SLSQP and keep the best feasible starting plan if local search does not improve it. Every reported P3 plan is feasible; none is claimed to be globally optimal. Solver status, iterations and time are stored per interval.

Because no-speculation forces `|x_t| <= |X_t|` for every planned trade whose sum is `X_t`, a C3 trade can neither reverse nor overshoot the need.

## C4 absolute combined-impact cost

For P2 and P3:

```text
C_impact,t = |x_t * (G_t + J_t)| / 100
total cost = fee_t + C_impact,t
```

The absolute value is taken of the combined term, not of each component. Signed `G_t`, `J_t` and the five-interval decay are unchanged. The signed current and historical columns are kept as diagnostics; they need not add to the C4 charge. P1 stays on the signed cost.

## Inputs and checks

All runs use the same 100 generated days (seeds 1-100, CV 0.5), 50 traders, 78 five-minute intervals, $100 reference price, fee 0.3 cents/share, `alpha = 0.02` and the same five-lag weights. Scenario fingerprints confirm every policy and configuration saw the same orders.

`run_experiment.py` produces the daily and interval tables. `postprocess_validate.py` checks inventory conservation and continuity, zero P2 inventory, the C2 floor and C3/C4 sign rule for P3, order completion, zero terminal inventory, net exchange trades equal net order flow, daily/interval cost reconciliation, the C4 absolute formula, identical P1/P2 execution across configurations, and reproduction of the saved P1/P2/P3 baselines. `analyze_negative_impact.py` produces the historical-impact attribution.
