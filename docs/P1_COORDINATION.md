# P1 Baseline and Shared Experiment Roadmap

## Current status

P1 direct routing is implemented on the `p1-direct-routing` branch.

- 24 P1 and experiment-reporting tests passed in Codespaces.
- Three experiment cases completed, with 1,000 simulated days each.
- All 3,000 P1 day-runs completed without failures.
- Results were committed in `ea0cb89`.
- These results establish P1 performance, not savings from P2 or optimization.

The Professor's baseline handout, handwritten impact notes, and confirmation
of signed historical impact take precedence over earlier model drafts.

## 1. Baseline inputs and assumptions

Each day contains 50 traders and 78 five-minute buckets.

| Type | Traders | Orders per trader/day | Window in buckets | Mean order shares |
|---|---:|---:|---|---:|
| F1 | 16 | 6 | 1 | 1,000 |
| F2 | 12 | 4 | 2 | 1,500 |
| M1 | 10 | 3 | 4 | 3,000 |
| M2 | 5 | 2 | 6 | 5,000 |
| S1 | 4 | 1 | 26 | 10,000 |
| S2 | 3 | 1 | Remaining day | 20,000 |

This produces 191 original orders per day.

Each trader draws one fair buy/sell direction for the entire day.
Each original order receives an eligible uniform starting bucket and a
lognormal quantity. Orders split evenly across their execution windows.

Working conventions:

- Starting-time draws are independent; overlapping orders are allowed.
- Fixed-window orders must finish by bucket 78.
- S1 starts in buckets 1–39.
- S2 starts in buckets 1–12 and executes through bucket 78.
- Fractional shares are allowed.
- Baseline order-size coefficient of variation is 0.5.
- Fee is provisionally 0.3 cents/share.
- Square-root impact coefficient is 0.02.
- Impact recovers linearly to zero after six buckets.
- Pre-day impact is zero.
- Constant reference price is $100 for reporting.
- There is no independent random stock-price process in P1.

The handout contains conflicting fee statements and unclear signal-time
notation. The settings above make our current interpretation explicit.

## 2. Common notation, units and timing

- k: trader.
- t: five-minute bucket.
- h: age of an impact in buckets.
- x(k,t): nonnegative shares trader k executes in bucket t.
- s(k): +1 for a buyer, -1 for a seller.
- x(t): signed external desk execution where a desk exists.
- B(t), S(t): actual external buy and sell quantities.
- G(t): newly generated signed impact, in cents/share.
- J(t): remaining historical signed impact, in cents/share.
- I(t): physical desk inventory, where applicable.
- f: fee in cents/share.
- C(k,t): execution cost in dollars.

Code intervals are 0–77. Displayed bucket numbers are 1–78.

P1 execution cost:

C(k,t) = x(k,t) [f + alpha sqrt(x(k,t)) + s(k) J(t)] / 100

P1 newly generated impact:

G(t) = alpha [sqrt(B(t)) - sqrt(S(t))]

Common historical-impact rule:

J(t) = sum over h=1,...,5 of [(6-h)/6] G(t-h)

Use zero for pre-day G values. Six-bucket-old impact has zero weight.

Within each bucket:
1. Calculate J from earlier buckets.
2. Execute current trades and calculate their costs.
3. Calculate G from current external trading.
4. Carry that impact forward.

J has no trader index: it is a shared price adjustment.
Its cost or benefit depends on the trader's direction.
Do not replace negative historical-impact costs with zero.

P1 charges current impact on each trader's combined bucket quantity.
Its future impact state uses aggregate external buys and sells.
This distinction must remain explicit.

## 3. Reuse the same generated input days

The shared generator is:

`src.strategies.p1_baseline.generate_schedule(seed, cv)`

It returns:
- Original-order records.
- A DayScenario containing the scheduled execution pieces.

Use identical original orders and schedules across policies for each
case/seed pair. The runner records an original-order fingerprint in
`scenario_index.csv`.

Each policy must calculate its OWN external trades, G history and J history.
Do not reuse P1's realized impacts as inputs to another policy.

An online optimizer may observe only currently available information and
approved forecasts. The simulator's access to the full day does not authorize
revealing future orders to the optimizer.

## 4. Policy differences requiring agreement

P1:
- Fixed scheduled executions.
- Every share trades externally.
- No matching, desk inventory or optimization.

P2:
- Same scheduled trader executions.
- Match opposing shares within the same bucket.
- Execute only the signed residual externally.
- No end-of-bucket inventory or optimization.

For one signed external desk trade:

G(t) = alpha sign(x(t)) sqrt(abs(x(t)))

Optimization:
- Declare its decisions, constraints and information access.
- Confirm whether trader fills remain fixed or may wait until deadlines.
- If fills may be delayed, label this as additional service flexibility.
- Record any inventory/participation limits and terminal-inventory rule.
- Document solver status, failures and runtime.

## 5. Shared experiment cases

| Case | CV | Days | Seeds |
|---|---:|---:|---|
| baseline | 0.50 | 1,000 | 1–1,000 |
| cv_low | 0.25 | 1,000 | 1–1,000 |
| cv_high | 1.00 | 1,000 | 1–1,000 |

Only order-size variability changes between cases.
Mean quantities, trader mix, windows and recovery remain fixed.

Within each case, compare policies on identical inputs.
Across cases, quantities intentionally differ.

If optimization is expensive, begin with seeds 1–100 for all three
policies and clearly label that smaller common comparison.

## 6. Connect another policy to the runner

File: `experiments/p1_experiments.py`

Register a validated adapter in `POLICIES`.

Each adapter receives:

`original_orders, scenario, reference_price`

It returns:

`buckets, trades`

Bucket results must contain one row per bucket with:
- bucket
- external_buy_shares
- external_sell_shares
- fee_dollars
- current_impact_cost_dollars
- old_impact_cost_dollars
- total_cost_dollars

Desk policies must also provide:
- matched_shares_one_side

Count each internal buyer/seller match once.

Trader allocation records must include:
- trader_type
- The four dollar cost fields listed above.

Allocated costs must sum to total policy costs. The team must document how
desk costs and benefits are allocated to trader types. This allocation
convention is not settled by the P1 implementation.

## 7. Common comparison metrics

Report:
- Mean daily execution cost and its uncertainty.
- Fees, current impact and historical impact separately.
- External shares.
- Internal matching rate.
- Cost per share by trader type.
- Paired savings relative to P1.
- Failed runs and runtime.

Basis points:

10,000 × execution cost / gross original scheduled reference value

Use the SAME original scheduled-value denominator across policies,
not each policy's external traded value.

Netting rate:

2 × one-sided internally matched shares / gross scheduled shares

Type cost/share:

Allocated type cost / original requested shares of that type

Savings for each matched day:

P1 cost - alternative policy cost

Calculate the confidence interval from the daily paired savings.
Positive savings mean the alternative costs less.

Retain and report failed runs. Do not silently exclude infeasible days.

## 8. Reproduce tests and experiments

Run from the repository root:

```bash
python -m unittest discover -s tests -p 'test_p1*.py' -v
