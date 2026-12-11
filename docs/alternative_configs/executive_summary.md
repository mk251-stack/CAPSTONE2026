# Executive summary: matched-assumption P1/P2/P3 comparison

## Experimental design

The study uses the same generated orders and trader attributes for 100 days (seeds 1–100), with 78 five-minute intervals, zero initial inventory, common deadlines, a $100 reference price, a $0.30/share fee, alpha 0.02, and the existing five-lag signed impact memory. P1 is unchanged. Source P2/P3 implementations are preserved; the experimental P2 variant is separately identified in `models.py`.

The source P2 executes each interval's net requirement immediately and ends at zero inventory, so it cannot share signed inventory permissions with an inventory-carry optimizer. The matched comparison uses a fixed, deterministic P2 heuristic: internally match same-interval orders, then split the current known signed net need evenly over remaining intervals and close flat. P3 optimizes the external execution timing. C1's primary P3 comparison uses schedule fills, matching P2; the exact arrival-fill source P3 is retained separately.

The supplied Baseline Model PDF describes fees-only P1 pseudocode, while repository P1 also charges current and historical impact. P1 is preserved unchanged, so results reproduce the code. Full assumptions and the distinction between source P2 and the P2 heuristic are documented in `model_audit.md`.

## Mean cost and inventory by matched configuration

| Configuration | Policy | Mean total cost/day | Mean fees | Mean current impact | Mean historical impact | Mean |I| | Mean peak |I| | Gross external shares/day |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | P1 | $4,248.69 | $1,233.13 | $2,387.32 | $628.24 | 0 | 0 | 411,043 |
| C1 | P2 | $1,757.16 | $191.93 | $477.48 | $1,087.75 | 12,209 | 26,304 | 63,976 |
| C1 | P3 (schedule-fill primary) | $1,072.57 | $243.69 | $1,249.66 | $-420.78 | 13,002 | 29,649 | 81,229 |
| C2 | P1 | $4,248.69 | $1,233.13 | $2,387.32 | $628.24 | 0 | 0 | 411,043 |
| C2 | P2 | $2,052.46 | $231.45 | $659.94 | $1,161.07 | 7,654 | 19,177 | 77,149 |
| C2 | P3 | $1,729.88 | $256.60 | $1,108.38 | $364.90 | 8,946 | 21,835 | 85,533 |
| C3 | P1 | $4,248.69 | $1,233.13 | $2,387.32 | $628.24 | 0 | 0 | 411,043 |
| C3 | P2 | $1,757.16 | $191.93 | $477.48 | $1,087.75 | 12,209 | 26,304 | 63,976 |
| C3 | P3 | $1,328.20 | $198.55 | $984.01 | $145.64 | 12,521 | 27,862 | 66,182 |
| C4 | P1 | $4,248.69 | $1,233.13 | $2,387.32 | $628.24 | 0 | 0 | 411,043 |
| C4 | P2 | $1,760.56 | $191.93 | $477.48 | $1,087.75 | 12,209 | 26,304 | 63,976 |
| C4 | P3 | $1,327.52 | $198.69 | $993.67 | $134.93 | 12,521 | 27,879 | 66,230 |

## P3 optimizer versus P2 heuristic

Each paired estimate is P3 minus P2 on the same day and order-flow scenario. Negative cost differences favor P3. For C1, P3 means the schedule-fill companion.

| Configuration | Paired cost difference (P3−P2) | 95% paired CI | P3 mean |I| change | P3 gross-volume change |
|---|---:|---:|---:|---:|
| C1 | $-684.59 | [$-796.65, $-572.53] | 793 shares | 17,253 shares/day |
| C2 | $-322.58 | [$-381.89, $-263.27] | 1,292 shares | 8,384 shares/day |
| C3 | $-428.96 | [$-501.18, $-356.73] | 312 shares | 2,206 shares/day |
| C4 | $-433.04 | [$-505.72, $-360.36] | 312 shares | 2,254 shares/day |

### Cost components

- **C1:** P3 minus P2 is $51.76 in fees, $772.18 in current impact, and $-1,508.53 in signed historical impact.
- **C2:** P3 minus P2 is $25.15 in fees, $448.44 in current impact, and $-796.17 in signed historical impact.
- **C3:** P3 minus P2 is $6.62 in fees, $506.53 in current impact, and $-942.11 in signed historical impact.
- **C4:** P3 minus P2 is $6.76 in fees, $516.19 in current impact, and $-952.82 in signed historical impact.

## What each constraint changes

- **C2 nonnegative inventory:** both P2 and P3 enforce `I_t >= 0` after every interval's external trade and close flat. P2's mean cost changes by $295.30/day versus C1; P3's cost changes by $657.31/day versus the matched C1 P3. The P3 cost change is paired in `paired_differences.csv`.
- **C3 no-speculation:** both policies allow signed inventory. P2's no-opposite-need condition is redundant because `x_t=X_t/N_t` by construction; the implementation verifies that C1 and C3 P2 paths match. P3 retains optimized timing while each planned external trade follows the sign of its current known net need.
- **C4 absolute impact:** both policies use `fee + |x_t(G_t+J_t)|/100`; current and historical states remain signed. P3 uses the objective to select trades. P2 is a fixed heuristic, so its C4 path matches C3 and only its reported cost changes.
- **P1:** unchanged in all four configurations and shown as a fixed direct-routing reference.

## Source P2 reference and negative historical impact

The untouched source P2 immediate-netting reference averages $2,858.19/day, with mean absolute inventory 0 and gross external volume 132,178 shares/day. It is reported separately because its zero-carry execution mechanism cannot satisfy the common signed-inventory assumptions of C1/C3/C4.
For schedule-fill C1 P3, opposite-need trades average 8,210 shares/day and contribute $-27.94/day in gross negative historical cost (5.3% of all gross negative historical contributions). This is descriptive accounting, not a causal proof that the optimizer selected trades primarily to reduce historical cost. Need-aligned trades can also have negative historical cost through timing.

## Limits and artifacts

P3's nonlinear objective is solved locally; the notebook reports feasibility and solver diagnostics without claiming global optimality. The no-speculation sign rule is an explicit modeling choice, not a conclusion that all counter-direction trading is improper. C4 total cost uses an absolute impact penalty, so its signed current/historical columns are diagnostics and should not be summed to reconstruct the objective.

The five notebooks in `notebooks/configurations/` include daily cost distributions, inventory paths and exposure, external buy/sell/net/gross volume, and signed current/historical impact-memory states and costs. `paired_differences.csv` contains seed-paired P3-minus-P2 estimates and 95% confidence intervals. `p2_source_reference_daily.csv` preserves the original source P2 baseline separately.
