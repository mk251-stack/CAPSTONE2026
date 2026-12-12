# P1/P2/P3 under four configurations

P1 and P2 run the original source code (`src/strategies/p1_baseline.py`, `src/strategies/p2_netting.py`) unchanged in every configuration. P2 is same-interval netting: `x_t = B_t - S_t`, `I_t = 0`. It never carries inventory. Only P3's rules change between configurations; the constrained P3 variants are in `experiments/alternative_configs/models.py`. Full definitions: `model_audit.md`.

## Four configurations

- **C1 — original formulation:** P1 and P2 unchanged. P3 may hold signed inventory and trade without restriction.
- **C2 — nonnegative inventory:** P3 must keep `I_t >= 0` in every interval. P2 already has `I_t = 0`, so this holds automatically. P1 unchanged.
- **C3 — no speculative external trading:** P3 may only trade in the direction that reduces its known net need (`x_t * X_t >= 0`). P2 only executes each interval's residual net demand, so the rule is redundant for it. P1 unchanged.
- **C4 — no speculation + absolute combined impact:** C3 rules plus an impact cost of `|x_t(G_t+J_t)|/100` for P2 and P3. P3 optimizes this cost; P2 changes only its reported cost. P1 unchanged.

Every policy and configuration uses the same 100 days (seeds 1–100), parameters and deadlines, and all three policies fill customer orders on the same schedule.

## Running and refreshing results

From the repository root:

```bash
python -m experiments.alternative_configs.run_experiment --days 100 --workers 2
python -m experiments.alternative_configs.postprocess_validate
python -m experiments.alternative_configs.analyze_negative_impact
python -m experiments.alternative_configs.write_executive_summary
python -m experiments.alternative_configs.create_notebooks
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/configurations/*.ipynb
```

The run takes about 40 minutes on two cores. Outputs:

- `results/tables/alternative_configs/daily_metrics.csv` — one row per day, configuration and policy: fees, current/historical/total cost, external volume, internal matching, mean/max/peak/terminal inventory, opposite-need volume, solver diagnostics.
- `results/tables/alternative_configs/interval_results.csv` — one row per interval with trades, inventory, `G`, `J` and every cost component.
- `summary_statistics.csv`, `paired_differences.csv` — means with 95% intervals, and paired differences on the same days.
- `negative_impact_attribution*.csv`, `negative_impact_examples.csv`, `memory_definition_check.csv` — the historical-impact analysis.
- `configuration_1_reproduction_check.csv` — P1/P2/P3 against the saved source baseline.

Write-ups: `executive_summary.md` (findings) and `negative_historical_impact.md` (why P3's historical impact goes negative in C1).

## Figures

All charts in the six configuration notebooks and in `notebooks/p1_p2_p3_model_review.ipynb` are drawn by `experiments/alternative_configs/plots.py`, so they share one style. The module only plots columns that the experiment scripts already computed; it does not change any result.

- Colour always means the policy: P3 blue, P2 orange, P1 gray (reference). The blue/orange pair passes a colour-blind separation check; bar values are printed on the chart, so no figure relies on colour alone.
- Configurations are told apart by position or panel, never by colour.
- Headlines and subtitles that state a finding are computed from the data in the figure, so they change if the results change.
- Every figure is also saved as a PNG for slides: `results/figures/configurations/<overall|C1|C2|C3|C4|negative_impact|model_review>/`.

The notebooks are under `notebooks/configurations/` (one per configuration, an overall comparison, and `P3_Negative_Historical_Impact.ipynb`). Summary CSVs are generated under `results/tables/alternative_configs/`; the repository ignores generated files in `results/tables/`, so they need to be regenerated after cloning. The executed notebooks retain their tables and plots.

P3 is nonconvex. Its constrained variants use scaled multi-start SLSQP and retain a feasible starting plan if local search does not improve it. Feasibility does not imply global optimality; solver status, time, iterations, and feasibility checks are included in the outputs.

The supplied Baseline Model PDF's P1 pseudocode is fees-only, while the checked-in P1 implementation also charges current and historical impact. This experiment preserves P1 source behavior and documents the discrepancy in `model_audit.md`.
