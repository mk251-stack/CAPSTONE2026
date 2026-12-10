# P2 Schedule Netting

Branch: `feature/p2-schedule-netting`, from `main`. It depends on `p1-direct-routing` (PR #4): merge #4 first.

## What P2 does

P2 uses the same input days and scheduled pieces as P1
(`generate_schedule(seed, cv)`). In each bucket a central desk:

1. Combines each trader's pieces, giving scheduled buys B(t) and sells S(t).
2. Matches min(B, S) shares internally (no fee, no impact).
3. Executes only x(t) = B(t) - S(t) on the exchange.
4. Ends the bucket with zero inventory.

Costs follow `docs/P1_COORDINATION.md`, in cents converted to dollars:

- fee: f |x| / 100
- current impact: x G(t) / 100, with G(t) = alpha sign(x) sqrt(|x|)
- old impact: x J(t) / 100, with J from P2's OWN earlier G values

Code: `src/strategies/p2_netting.py`. It imports FEE, ALPHA and
`remaining_impact` from `p1_baseline.py`, so the two policies cannot drift apart.
`experiments/p2_experiments.py` registers P2 with the P1 runner without editing it.

## Provisional cost allocation (needs team agreement)

Each bucket's desk cost goes to traders on the excess side, in proportion to
their scheduled shares (the shares the desk actually filled under pro-rata
matching). Traders on the short side are fully matched and pay nothing in that
bucket. This only affects cost per trader type, never total cost.

## Results (seeds 1-1,000 per case, identical days for P1 and P2)

| Case | P1 mean $/day | P2 mean $/day | Paired savings $/day (95% CI) | Days P2 cheaper |
|---|---:|---:|---:|---:|
| baseline (CV 0.5) | 4,283.81 | 2,991.74 | 1,292.07 (1,252.86 - 1,331.28) | 96.0% |
| cv_low (CV 0.25) | 4,076.40 | 2,726.07 | 1,350.33 (1,313.68 - 1,386.98) | 96.5% |
| cv_high (CV 1.0) | 5,006.08 | 3,931.32 | 1,074.76 (1,027.24 - 1,122.28) | 92.5% |

Baseline case: about 67% of scheduled shares are netted internally and external
shares fall from about 407,600 to about 134,500 per day. Fees fall from $1,223 to
$404 and current impact from $2,378 to $1,372, but old-impact cost rises from
$683 to $1,216.

The old-impact increase comes from the impact conventions: P1's memory uses
alpha (sqrt(B) - sqrt(S)), which nearly cancels when buys and sells are similar,
while P2's memory uses alpha sign(x) sqrt(|x|) of the net trade. The team should
confirm these conventions before the comparison is final.

Reproduce:

```bash
python -m unittest discover -s tests -p 'test_p*.py' -v
python -m experiments.p2_experiments --replications 1000 --sensitivity-days 1000 --output results/tables/p1_p2_comparison
```

## Analysis, sensitivity and handoff

* Report: `notebooks/p2_analysis_report.ipynb` (reliability, metrics, figures, robustness, sensitivity).
* Sensitivity (1,000 baseline days, one parameter changed at a time): P2 saves
  24%-38% of P1 cost across fee 0.15-0.6 and alpha 0.01-0.04, and 22%-51% across
  impact memory of 10 to 0 buckets; it is cheaper on at least 89% of days in every setting.
* How to re-run everything, what to do when data changes, and how to add P3: `docs/P2_HANDOFF.md`.

## Extension: desk inventory (P2_inv)

`src/strategies/p2_inventory.py` lets the desk carry a long position between
buckets: never short (I >= 0), at most L shares, shrinking to zero over the last K
buckets so the desk ends the day flat. Every trader's piece is still filled in its
own bucket, from the desk's book. Each share held costs h cents per bucket; the
default h ~ 0.025 is financing at 5% a year on a $100 share (our assumption).
L = 0 is exactly P2.

Baseline case, L = 10,000 shares, K = 6, seeds 1-1,000 (all runner checks passed):

| Policy | Mean $/day | Holding $/day | vs P2 | vs P1 | Days cheaper than P2 | Exchange shares/day |
|---|---:|---:|---:|---:|---:|---:|
| P2 | 2,991.74 | 0 | - | -30% | - | 134,529 |
| P2_inv | 2,316.49 | 90.56 | -23% | -46% | 94.6% | 76,160 |

Cheapest limit by holding cost: 20,000 shares at the financing rate (25% below P2),
10,000 at 4x (13%), 2,500 at 10x (2%). Notebook Section 5 has the sweep and figures.

Liam's runner requires total = fees + impacts, so `p2_inventory_experiments`
wraps its `summarize_run` (without editing it): holding cost is checked
separately, then added to the total and reported as `holding_cost_dollars`.

```bash
python -m experiments.p2_inventory_experiments --sweep --days 1000
python -m experiments.p2_inventory_experiments --replications 1000 --sensitivity-days 1000 \
    --output results/tables/p2_inventory_comparison
```
