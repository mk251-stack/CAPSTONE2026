# P3 opposite-need and historical-impact audit

## Definitions and limits

At each interval, the signed known net need is outstanding known buys minus outstanding known sells minus current desk inventory after that interval's customer fills. A trade is flagged as **opposite-need** when its signed external trade `x_t` has the opposite sign. This is a useful risk flag: it increases the external position required to flatten against the currently known book. It does not prove the trade is inappropriate; later order arrivals, inventory management, and execution timing can change its interpretation.

A negative historical-impact cost is counted directly where `x_t * J_t < 0`. The amounts below are realized interval accounting, not a causal decomposition of why a nonconvex optimizer selected a plan. Restricting trade signs changes the entire re-optimized path, so the C3-minus-C1 difference is not equal to the negative historical cost sitting in opposite-need intervals.

## C1 schedule-fill P3: direct attribution

Across 100 days, P3 averages 81,229 shares of external gross volume and 8,210 opposite-need shares per day (10.1% as the ratio of mean volumes; the mean of daily percentages is reported separately in `daily_metrics.csv`). The mean signed historical-impact cost is $-420.78/day.

Against P1 in C1, schedule-fill P3 lowers mean daily total cost by $3,176.13. The accounting breakdown is $989.44 lower fees, $1,137.66 lower current impact, and $1,049.02 lower signed historical impact. This is a cost-component decomposition, not a causal attribution to a particular trade class.

Opposite-need intervals contribute $-27.94/day in gross negative historical-impact cost and $13.48/day in positive contributions, for a net $-14.46/day. Their gross negative contribution is 5.3% of all gross negative historical-impact cost. Need-aligned intervals account for the remaining $-406.32/day net historical-impact reduction.

Among the flagged opposite-need trades, 5,015 shares/day also trade against the signed historical state (`x_t * J_t < 0`). This is the subset with a direct favorable historical-cost sign; it is still not proof that historical impact was the optimizer's primary motive.

A short-horizon sequence diagnostic finds 53.9 opposite-need trade intervals per day followed by an opposite-signed external trade within five buckets. In 94.6% of those sequences, the reversal trade aligns with the updated known net need. The original counter-need trade averages 8,207 shares/day across these sequences. This identifies candidate short-lived round trips but does not match equal quantities or establish intent; new order flow can also change the need.

## Reference and constrained comparisons

The exact C1 arrival-fill P3 reference has $-418.50/day signed historical impact, with $-28.27/day gross negative impact in opposite-need intervals (5.4% of its gross negative historical-impact total). Its pattern is similar to the schedule-fill companion.

C3 prohibits opposite-need trades but preserves execution timing and impact memory. It still records 3,899 shares/day of need-aligned external trades against the historical state, while net historical-impact cost is $145.64/day. The optimizer can still time need-aligned trades around impact memory, though the positive net historical cost shows that favorable intervals do not outweigh the unfavorable ones in aggregate.

Relative to C1 schedule-fill P3, C3 raises mean total cost by $255.63/day (paired estimate is in `paired_differences.csv`) and raises net historical-impact cost by $566.42/day. The latter is far larger than the $14.46/day net cost observed directly in opposite-need intervals because the sign restriction re-optimizes many need-aligned trades too. The effect is therefore not attributable solely to those flagged intervals.

## Files and interpretation

`speculation_impact_attribution.csv` contains cross-day means by configuration; `speculation_impact_attribution_daily.csv` contains the per-seed values. The main `interval_results.csv` remains the source for interval-by-interval review. Treat opposite-need volume as a diagnostic category, not a verdict. The most defensible interpretation is that the baseline P3 uses both favorable timing of need-aligned trades and a smaller set of counter-need trades; the direct historical-cost accounting attributes only a small share of its gross negative historical contribution to the latter.
