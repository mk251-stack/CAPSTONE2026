# Why P3's historical impact goes negative in C1

Data: 100 days (seeds 1–100), `results/tables/alternative_configs/`. Tables: `negative_impact_attribution.csv` (means per day), `negative_impact_attribution_daily.csv` (per day), `negative_impact_examples.csv`, `memory_definition_check.csv`. Script: `experiments/alternative_configs/analyze_negative_impact.py`. Notebook: `notebooks/configurations/P3_Negative_Historical_Impact.ipynb`.

All amounts are realized accounting from the simulation. They show what each policy did, not what the optimizer "intended"; the optimizer has no intent beyond minimizing its objective.

## Short answer

- `x_t J_t` is negative whenever the desk trades against the impact its own recent trades left behind. All three policies do this sometimes.
- P1 and P2 do it only by accident, when the net client flow flips direction. On balance they always pay: historical impact is **+$628/day** for P1 and **+$1,128/day** for P2.
- P3 does it on purpose. In C1 it earns back **$524/day** and pays only **$101/day**, a net **−$423/day**. 81% of its exchange volume trades against `J`, against 27% for P1 and P2.
- The mechanism is a two-step pattern. P3 places many **small trades opposite to its known need** (54 intervals a day, about 150 shares each). Under square-root impact a small trade moves the price far more per share than a large one, so these trades cheaply build up `J` in the opposite direction. P3 then makes a **large need-aligned trade** into that `J`.
- So only **5%** of the earned-back amount is booked on the opposite-need trades themselves, but **96%** ($501 of $524/day) is earned on need-aligned trades meeting `J` that the opposite-need trades created. Those set-up trades cost $56/day in fees and current impact and earn $515/day back.
- This is speculation, not normal execution timing: 99.7% of the opposite-need trades are reversed within five intervals, and nearly all of P3's gain disappears once they are banned. In C3, P3's historical impact is **+$141/day**.
- The absolute penalty in C4 removes the reward completely: under `|x(G+J)|` a negative combined term is charged, not credited. P3's combined term is negative in only 0.2 intervals a day in C4 (35.7 in C1).

## 1. Why `x_t J_t` can be negative

The historical-impact cost of interval t is `x_t J_t / 100`, where `J_t = Σ_{h=1..5} (6−h)/6 · G_{t−h}` is the decayed signed impact of the desk's own trades in the previous five intervals. There is no outside market impact in the model, so `J_t` is always self-made.

- Buying (`x > 0`) while earlier buys still push the price up (`J > 0`): cost is positive. The desk pays for its own pressure.
- Selling (`x < 0`) while earlier buys still push the price up (`J > 0`): cost is negative. The desk sells at a price it raised itself and books a gain.

The cost is linear in `J` and signed, so a trade against `J` is always rewarded. Nothing in C1 stops a policy from creating `J` in one direction in order to trade against it later.

Negative inventory is not the cause. P2 has zero inventory every interval and still books negative historical cost in 26 intervals a day.

## 2. How much each policy earns back, and where it comes from

Mean $/day over 100 days.

| | P1 | P2 | P3 C1 | P3 C2 | P3 C3 | P3 C4 |
|---|---:|---:|---:|---:|---:|---:|
| Historical impact paid (x·J > 0) | $786 | $1,449 | $101 | $621 | $156 | $150 |
| Earned back (x·J < 0) | −$158 | −$320 | −$524 | −$247 | −$15 | −$14 |
| **Net historical impact** | **$628** | **$1,128** | **−$423** | **$374** | **$141** | **$136** |
| Share of exchange volume against J | 27% | 27% | 81% | 40% | 9% | 9% |
| Earned back on opposite-need trades | — | — | −$28 | −$31 | — | — |
| Earned back on need-aligned trades | −$158 | −$320 | −$496 | −$216 | −$15 | −$14 |
| … of which J came from opposite-need trades | — | — | −$501 | −$211 | — | — |
| … of which J came from need-aligned trades | −$158 | −$320 | +$5 | −$5 | −$15 | −$14 |

P1 and P2 are identical in every configuration. For P1 the volume share uses its net exchange flow `B−S`, which is what its historical cost is charged on.

## 3. Does P3 deliberately trade against its need?

Yes, systematically, in C1:

- **Frequency:** P3 trades opposite to its known need in 54 of 78 intervals a day.
- **Size:** these trades average 151 shares, against 3,127 shares for its need-aligned trades. They are 9.4% of its exchange volume.
- **Reversal:** 99.7% of them are followed by a trade in the other direction within five intervals.
- **Cost and payoff:** they cost $56/day in fees and current impact. The `J` they create earns $515/day back across all P3 trades.
- **Counterfactual:** banning them (C3) raises P3's cost by $259/day and turns its historical impact from −$423 to +$141/day.

Why it works: impact is `α·√|x|` per share. A 150-share trade moves the price `α√150 ≈ 0.24` cents for a current cost of about $0.37. A 3,000-share trade into that leftover pressure saves about `3,000 × 0.24 × 5/6 / 100 ≈ $6`. Square-root impact makes small trades a cheap way to move the price, and signed memory lets the desk collect on it. In the literature on transient impact this is called price manipulation; the C1 model allows it.

Normal timing versus speculation. Not every negative historical cost is speculation:

- **Normal timing:** a need-aligned trade meets opposite `J` because the need itself changed sign after new orders arrived. For P3 this is small: need-aligned trades meeting `J` from earlier need-aligned trades net **+$5/day** in C1. In C3, where speculation is banned, the remaining earned-back amount is $15/day, and all of it is this kind.
- **Speculation:** the desk trades against its need to create `J`, then trades into it. For P3 in C1 this accounts for **$529/day** earned back (−$28 directly plus −$501 on the follow-up trades).

## 4. Why P1 and P2 behave differently

Neither P1 nor P2 chooses its exchange trades; each sends whatever the interval's client flow requires. Their negative historical costs therefore happen only when the net client flow happens to reverse direction from one interval to the next. Since flows persist (each trader keeps one direction all day), most intervals continue in the same direction as the last few, and both policies pay on balance.

P2 pays more historical impact than P1 ($1,128 versus $628) for two reasons:

1. **Impact-memory definitions differ.** P1 records the impact of an interval as `G = α(√B − √S)` from gross buys and gross sells. P2 and P3 record `G = α·sgn(x)·√|x|` from the single net trade. With two-sided flow, `√B − √S` is much smaller than `√|B − S|`: mean `|G|` is 0.35 cents for P1 against 0.75 for the net definition on the same flow.
2. **Check:** recomputing P1's historical cost with the net-flow memory gives exactly P2's **$1,128/day**, because P1's net trade `B − S` equals P2's `x`. The whole P1/P2 difference in historical cost is therefore the memory definition, not the policy. P1's total is still far higher, because it pays current impact and fees on every gross share.

P2 and P3 use the same impact and memory definition. The memory check confirms that for every policy and configuration, `J_t` equals the weighted sum of the recorded `G` in earlier intervals and the historical cost equals `x_t J_t / 100` (largest error 1e-13). The P2/P3 gap is therefore not a definitional artefact; the P1/P2 gap in historical impact is.

## 5. Time of day (C1)

Mean historical-impact cost per interval:

| Intervals | P1 | P2 | P3 |
|---|---:|---:|---:|
| 1–20 | $6.7 | $11.4 | −$1.6 |
| 21–40 | $9.1 | $17.3 | −$3.7 |
| 41–60 | $7.7 | $14.4 | −$5.4 |
| 61–70 | $8.9 | $15.3 | −$11.8 |
| 71–76 | $8.9 | $15.2 | $0.2 |
| 77–78 | $7.3 | $11.2 | −$45.9 |

P1 and P2 are flat through the day because they follow the client flow. P3 delays and bunches its exchange trades, so its need grows into the close. Its last two intervals average 6,112 shares and $137 of current impact; it sets up opposite `J` just before them, which is why its historical cost is most negative at the close.

## 6. Representative examples

From `negative_impact_examples.csv`:

- **A — P3 sets up and collects (seed 41, intervals 72–78).** Need is to sell about 20,000 shares. P3 sells 6,771 at interval 75, then buys 1,183 and 1,364 shares at 76–77 against its need. Those small buys earn $25 directly and turn `J` from −1.6 to +0.4 cents, so the final 23,840-share sale at interval 78 books −$93 of historical cost.
- **B — P3 normal timing (seed 30, intervals 10–16).** P3 makes small need-aligned buys at intervals 11–13. New sell orders then flip its need from +1,603 to −3,746 shares, and its need-aligned sale of 447 shares at interval 14 meets the positive `J` of those buys, booking −$0.96. This is timing after a change in need, not speculation, and in aggregate it is tiny for P3.
- **C — P2 net flow flips (seed 64, intervals 23–29).** Net client flow is mostly selling, so P2 pays $4–$78 per interval. At interval 27 the net flow is briefly +283 shares, which meets `J = −2.5` and books −$7. P2 earns back only when the flow happens to reverse.

## 7. What C4 changes

C4 charges `|x_t(G_t + J_t)| / 100`. The absolute value is taken of the combined term, so a trade that meets enough opposite `J` to make `x(G+J)` negative is charged for it instead of credited.

- **P3:** the reward for creating and collecting `J` disappears. Intervals with `x(G+J) < 0` fall from 35.7 a day in C1 to 0.2 in C4, and the amount they subtract falls from $17 to $0.10/day. P3's C4 plan is almost the same as its C3 plan ($1,325 versus $1,331/day; C4 − C3 = −$6/day, a local-optimum difference).
- **P2:** its trades do not change, but 16.4 intervals a day have `x(G+J) < 0` (the net flow reverses so sharply that `J` outweighs the trade's own `G`). Those intervals subtracted $116/day under signed cost and add $116/day under C4, so P2's reported cost rises by **$231/day**, from $2,858 to $3,089.
- **P1** stays on signed cost.

## 8. Conclusion

P3's negative historical-impact cost in C1 comes from a deliberate pattern of small opposite-need trades that create self-made price pressure, followed by large need-aligned trades into it. It is not a bug, not caused by negative inventory, and not caused by different impact formulas between P2 and P3. P1 and P2 cannot do it because they do not choose their exchange trades. C3 (no speculation) is the cleanest fair comparison between P2 and P3; C4 confirms the result, with P3 still about $1,760/day cheaper than P2.
