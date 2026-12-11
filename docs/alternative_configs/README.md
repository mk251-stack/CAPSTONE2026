# Matched-assumption P1/P2/P3 experiments

The source implementations in `src/strategies/` are reference code and remain untouched. Separate experimental variants live in `experiments/alternative_configs/`.

## Experimental P2 definition

The source P2 (`src/strategies/p2_netting.py::run_p2`) immediately sends each interval's net order flow externally and ends every interval at zero inventory. It cannot be compared with an inventory-carry optimizer under equal inventory permissions. The experiment therefore adds a separate **P2 equal-split carry heuristic** while preserving the source implementation unchanged:

1. Reveal orders at their arrival time and fill each known order's scheduled pieces by its deadline.
2. Match same-interval opposing customer orders internally, as P2 does.
3. After those fills, compute `X_t = outstanding known signed order quantity - inventory after fills`.
4. In the remaining `N_t` intervals, choose `x_t = X_t/N_t`. Recompute after each new arrival and schedule fill. Force `x_T = -inventory after final fills`, so the desk closes flat.

C1, C3, and C4 permit signed intermediate inventory with no extra inventory band. C2 applies the common P2/P3 restriction `I_t >= 0` after each interval's external trade. In C3 and C4, P2's no-speculation condition is redundant: its equal-split trade has the sign of `X_t` by construction. This rule retains P2's internal netting and gives it a fixed, transparent execution schedule; it is not the source P2 policy and does not optimize impact cost. P3 retains its distinct rolling-horizon optimization.

## Four configurations

- **C1 — unrestricted inventory:** P1 unchanged. P2 and P3 allow positive and negative inventory; no no-speculation rule. The exact arrival-fill P3 source reference is also shown, while schedule-fill P3 is the primary P2/P3 comparison so both policies fill the same scheduled pieces.
- **C2 — nonnegative inventory:** P1 unchanged. Both experimental P2 and P3 enforce `I_t >= 0` at every interval and close at zero. Neither has a no-speculation restriction.
- **C3 — no speculative external trading:** P1 unchanged. P2 and P3 allow signed inventory. Both obey the same sign rule relative to the current known net need. It is redundant for P2's equal-split rule; P3 keeps its own timing optimizer within the sign restriction.
- **C4 — no speculation plus absolute combined-impact penalty:** same inventory permissions and sign rule as C3. P2 and P3 are scored with `fee + |x_t(G_t+J_t)|/100`, preserving signed `G_t`, `J_t`, and the existing decay. P2 does not use cost to choose its trades, so C4 changes P2's reported cost only. P3 optimizes the absolute-impact objective.

All policies and configurations use the same generated order scenarios, seeds, initial inventory, parameters, and deadlines. P1 remains the checked-in direct-routing policy. P2/P3 cost, inventory, external buy/sell volume, and impact-memory paths are recorded at the interval level. The separate source P2 baseline is saved in `results/tables/alternative_configs/p2_source_reference_daily.csv`, not mixed into C1-C4.

## Running and refreshing results

From the repository root:

```bash
source .venv/bin/activate
python -m experiments.alternative_configs.run_experiment --days 100 --workers 4
python -m experiments.alternative_configs.postprocess_validate
python -m experiments.alternative_configs.analyze_speculation
python -m experiments.alternative_configs.write_executive_summary
python -m experiments.alternative_configs.create_notebooks
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/configurations/*.ipynb
```

When only the experimental P2 definition changes and the validated P1/P3 results remain valid, `python -m experiments.alternative_configs.recompute_p2_variants` replaces the P2 rows on the same fingerprinted scenarios and then the post-processing and notebook commands above should be rerun.

## Figures

All charts in the five configuration notebooks and in `notebooks/p1_p2_p3_model_review.ipynb` are drawn by `experiments/alternative_configs/plots.py`, so they share one style. The module only plots columns that the experiment scripts already computed; it does not change any result.

- Colour always means the policy: P3 blue, P2 orange, P1 gray (reference). The blue/orange pair passes a colour-blind separation check; bar values are printed on the chart, so no figure relies on colour alone.
- Configurations are told apart by position or panel, never by colour.
- Headlines and subtitles that state a finding are computed from the data in the figure, so they change if the results change.
- Every figure is also saved as a PNG for slides: `results/figures/configurations/<overall|C1|C2|C3|C4|model_review>/`.

The notebook artifacts are under `notebooks/configurations/`. Summary CSVs are generated under `results/tables/alternative_configs/`; the repository ignores generated files in `results/tables/`, so they need to be regenerated after cloning. The executed notebooks retain their tables and plots.

P3 is nonconvex. Its constrained variants use scaled multi-start SLSQP and retain a feasible starting plan if local search does not improve it. Feasibility does not imply global optimality; solver status, time, iterations, and feasibility checks are included in the outputs.

The supplied Baseline Model PDF's P1 pseudocode is fees-only, while the checked-in P1 implementation also charges current and historical impact. This experiment preserves P1 source behavior and documents the discrepancy in `model_audit.md`.
