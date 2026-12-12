# Executive summary: P1, P2 and P3 under four configurations

100 simulated trading days (seeds 1–100, CV 0.5), identical order flow for every policy and configuration. P1 (direct routing) and P2 (same-interval netting, zero inventory) are the original models in every configuration; only P3's rules change. All numbers are means per day.

## Headline

- **P2 versus P1:** same-interval netting costs $2,858/day against $4,249/day for direct routing (-33%). P2 is identical in C1–C3; only its reported cost changes in C4.
- **P3 versus P2:** P3 is cheaper in every configuration: -$1,786/day in C1, -$1,136 in C2, -$1,527 in C3 and -$1,764 in C4 (paired, P3 minus P2). P3 is cheaper on every one of the 100 days in all four configurations.
- **Rules cost P3 money:** relative to C1, the nonnegative-inventory rule raises P3's cost by $650/day and the no-speculation rule by $259/day.
- **Negative historical impact is a P3 effect:** in C1 P3's historical-impact cost is -$423/day, against $1,128 for P2 and $628 for P1. P3 makes many small trades opposite to its known need (54 intervals a day, about 151 shares each) that create price pressure, then makes large need-aligned trades into it: $501 of the $524/day it earns back comes from that pattern. With opposite-need trades banned (C3) P3's historical impact is $141/day. See `negative_historical_impact.md`.

## Consolidated comparison

| Config | Policy | Fees $ | Current impact $ | Historical impact $ | Total cost $ | External volume (shares) | Internal matching, same interval (shares) | Mean abs. inventory | Max inventory | Peak abs. inventory | Terminal inventory |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | P1 | $1,233 | $2,387 | $628 | $4,249 | 411,043 | 0 | 0 | 0 | 0 | 0 |
| C1 | P2 | $397 | $1,333 | $1,128 | $2,858 | 132,178 | 139,432 | 0 | 0 | 0 | 0 |
| C1 | P3 | $244 | $1,251 | -$423 | $1,072 | 81,298 | 139,432 | 12,996 | 16,877 | 29,653 | 0 |
| C2 | P1 | $1,233 | $2,387 | $628 | $4,249 | 411,043 | 0 | 0 | 0 | 0 | 0 |
| C2 | P2 | $397 | $1,333 | $1,128 | $2,858 | 132,178 | 139,432 | 0 | 0 | 0 | 0 |
| C2 | P3 | $255 | $1,093 | $374 | $1,722 | 85,010 | 139,432 | 8,763 | 21,703 | 21,703 | 0 |
| C3 | P1 | $1,233 | $2,387 | $628 | $4,249 | 411,043 | 0 | 0 | 0 | 0 | 0 |
| C3 | P2 | $397 | $1,333 | $1,128 | $2,858 | 132,178 | 139,432 | 0 | 0 | 0 | 0 |
| C3 | P3 | $199 | $991 | $141 | $1,331 | 66,231 | 139,432 | 12,581 | 16,028 | 27,706 | 0 |
| C4 | P1 | $1,233 | $2,387 | $628 | $4,249 | 411,043 | 0 | 0 | 0 | 0 | 0 |
| C4 | P2 | $397 | $1,333 | $1,128 | $3,089 | 132,178 | 139,432 | 0 | 0 | 0 | 0 |
| C4 | P3 | $197 | $992 | $136 | $1,325 | 65,693 | 139,432 | 12,589 | 16,050 | 28,157 | 0 |

In C4 the P2 and P3 totals use `|x(G+J)|`; their signed current and historical columns are diagnostics and do not add up to the total.

## Paired differences (same days, 95% intervals)

| Comparison | Mean $/day | 95% CI |
|---|---:|---:|
| P2 − P1 | -$1,391 | -$1,514 to -$1,267 |
| C1: P3 − P2 | -$1,786 | -$1,893 to -$1,679 |
| C2: P3 − P2 | -$1,136 | -$1,230 to -$1,041 |
| C3: P3 − P2 | -$1,527 | -$1,623 to -$1,432 |
| C4: P3 − P2 | -$1,764 | -$1,863 to -$1,666 |
| P3: C2 − C1 | $650 | $553 to $747 |
| P3: C3 − C1 | $259 | $218 to $300 |
| P3: C4 − C3 | -$6 | -$12 to $1 |
| P2: C4 − C3 (reported cost only) | $231 | $218 to $244 |

## What each configuration does

- **C1:** P3 keeps signed inventory (mean |inventory| 12,996 shares, peak 29,653) and trades in bursts. 9.4% of its exchange volume goes against its known need.
- **C2:** P3 may not go short. Its cost rises to $1,722/day; it can hold shares for later buyers but can no longer sell shares before it has them. P2 is unaffected (zero inventory).
- **C3:** every P3 trade moves toward its need. Cost $1,331/day; P3 still times its trades, so it keeps most of its advantage over P2. P2 is unaffected.
- **C4:** negative combined impact is charged instead of credited. P2's reported cost rises from $2,858 to $3,089/day with identical trades, because 16.4 of its intervals a day have x(G+J) < 0. P3 re-optimizes and ends at $1,325/day.

## Validation

All checks in `postprocess_validate.py` passed: P2 inventory is zero in every interval; P1 and P2 trades and impact states are identical in C1–C4; P1 and P2 reproduce the saved source baseline exactly; P3 inventory is never negative in C2 and never trades against its need in C3/C4; every order is filled and every day closes flat; net exchange trades equal net order flow; daily costs equal the sum of interval costs; the C4 charge equals |x(G+J)|/100.

P3 is nonconvex. C1 uses the source L-BFGS-B planner and C2–C4 use multi-start SLSQP; every plan is feasible but only locally optimal. Reruns on other machines differ by well under 1% of cost.

Run: 100 days, Python 3.13.18, numpy 2.5.3, scipy 1.18.1, 36 min on 2 workers.
