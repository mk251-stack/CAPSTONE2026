"""Write notebooks/weighted_p3_sensitivity.ipynb (run after run_weighted.py, both stages)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md(r"""# Weighted optimization: fees versus market impact in P3 (C4)

How does P3 change when the desk cares more about transaction fees or more about market impact? This notebook adds a weight to the two parts of P3's objective and reruns the finalized C4 model under five weightings. P1 and P2 are not involved: their trades are fixed by rule.

$$\min\ \lambda\,\widetilde{\text{Fee}} + (1-\lambda)\,\widetilde{\text{Impact}},\qquad \text{Fee}=c_f\sum_\tau|x_\tau|,\quad \text{Impact}=\sum_\tau\big|x_\tau(G_\tau+J_\tau)\big|$$

| Scenario | Fee weight λ | Impact weight 1 − λ |
|---|---:|---:|
| S1 Impact-focused | 0% | 100% |
| S2 Impact-prioritized | 25% | 75% |
| S3 Balanced | 50% | 50% |
| S4 Fee-prioritized | 75% | 25% |
| S5 Fee-focused | 100% | 0% |

Everything else is the final C4 setup: schedule fills, no speculation (every exchange trade moves toward the known net need), absolute-value impact, the same five-interval memory, inventory free in sign and flat at the close, and the same 100 days (seeds 1–100, CV 0.5) as the final comparison.

Reproduce from the repository root (about 30 minutes on two cores):
```bash
python -m experiments.weighted_p3.run_weighted --stage anchors  --days 100 --workers 2
python -m experiments.weighted_p3.run_weighted --stage weighted --days 100 --workers 2
jupyter nbconvert --to notebook --execute --inplace notebooks/weighted_p3_sensitivity.ipynb
```"""),
code("""import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import display, Markdown
ROOT = Path.cwd()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from experiments.alternative_configs import models
from experiments.weighted_p3 import plots as W
W.setup()
pd.set_option("display.width", 200)
T = ROOT / "results/tables/weighted_p3"
d = pd.read_csv(T / "daily_results.csv")
iv = pd.read_csv(T / "interval_results.csv")
ref = json.loads((T / "reference_values.json").read_text())
man = json.loads((T / "manifest.json").read_text())
final = pd.read_csv(ROOT / "results/tables/final_comparison/daily_results.csv").query("case == 'baseline'")
d.groupby("scenario").seed.nunique().to_frame("days")"""),

md("""## 1. How large are the two parts of the objective?

Before choosing a normalization, look at what the two terms are in the existing model. The table gives the daily dollars for each model under the final convention (fees plus absolute-value impact, CV 0.5)."""),
code("""m = final.groupby("policy")[["fee", "impact_abs", "total_abs"]].mean()
m["impact / fee"] = m.impact_abs / m.fee
m.round(1)"""),
md("""Impact is 3 to 7 times the fees in dollars, so an unweighted sum is driven mostly by impact. That is the reason to normalize: without it, a weight of 50/50 on raw dollars still lets impact dominate.

### The key property of C4: inside every plan, the fee is fixed

Under C4, every planned exchange trade has the sign of the known net need $X_t$ and the plan delivers exactly $X_t$ (the no-speculation rule). For same-sign trades, $\\sum_\\tau |x_\\tau| = |\\sum_\\tau x_\\tau| = |X_t|$, so

$$\\text{planned fee} = c_f \\sum_\\tau |x_\\tau| = c_f\\,|X_t| \\quad\\text{for every feasible plan.}$$

P3 cannot change the fee of a plan by choosing when to trade; it can only change the impact. The check below takes a real planning problem (seed 1, interval 30, from the impact-focused run) and evaluates several feasible plans."""),
code("""z = iv[(iv.scenario == "S1_impact_focused") & (iv.seed == 1)].sort_values("interval")
t = 29                                     # 0-based: interval 30
X = float(z.need.iloc[t]); G = z.G.to_numpy(); n = 78 - t
w = models.WEIGHTS
j_hist = np.array([sum(w[h-1] * G[tau-h] for h in range(1, len(w)+1) if 0 <= tau-h < t) for tau in range(t, 78)])
def cost(x):
    zz = np.sign(x) * np.sqrt(np.abs(x))
    tot = models._objective_and_gradient(zz, j_hist, absolute_impact=True)[0] / 100
    fee = models.FEE * np.abs(x).sum() / 100
    return fee, tot - fee
opt, *_ = models._solve_plan(X, j_hist, no_speculation=True, absolute_impact=True)
plans = {"Optimized (C4)": opt, "Even split": np.full(n, X / n), "All now": np.r_[X, np.zeros(n-1)],
         "All at the close": np.r_[np.zeros(n-1), X], "Front-loaded (decreasing)": X * np.arange(n, 0, -1) / np.arange(n, 0, -1).sum()}
check = pd.DataFrame({k: dict(zip(["planned fee $", "planned |impact| $"], cost(v))) for k, v in plans.items()}).T
print(f"Known net need X = {X:,.0f} shares over {n} remaining intervals")
check.round(2)"""),
md("""Every plan has the same fee; only impact differs. Consequences, before any simulation:

- **For any λ < 1**, the fee term is a constant on the feasible set of each plan, so the weighted problem has exactly the same minimiser as the impact-only problem, whatever the weights and whatever the normalization. Any difference between S1–S4 must come from the numerical solver. The planning problem is nonconvex, so the solver can land in different local optima of similar cost.
- **For λ = 1**, the objective is constant over all feasible plans: every plan is optimal. The solver keeps its first starting plan, which spreads the remaining need evenly over the remaining intervals. S5 is therefore "trade without regard to impact", not a plan that reduces fees.
- Realized daily fees can still differ between scenarios, because the need $X_t$ evolves with new orders: trading later leaves more time for opposite orders to arrive and net internally. The planner does not see future orders, so it cannot aim for this."""),

md("""## 2. Normalization

**Method: utopia–nadir (payoff-table) normalization.** This is the standard way to make weights in a weighted-sum objective mean relative priorities rather than relative magnitudes (Marler & Arora, *Structural and Multidisciplinary Optimization*, 2004). Each objective is rescaled by the range it spans between the two single-objective solutions:

$$\\widetilde{\\text{Fee}} = \\frac{\\text{Fee} - F^U}{F^N - F^U},\\qquad \\widetilde{\\text{Impact}} = \\frac{\\text{Impact} - I^U}{I^N - I^U}$$

- $F^U, I^U$ (utopia): the best value of each objective over the two anchor runs.
- $F^N, I^N$ (nadir): its worst value over the anchors.
- The anchors are S1 (λ = 0, impact only) and S5 (λ = 1, fee only), run first on the same 100 days. Their daily means form the payoff table.

**Why this method.** After rescaling, both terms run from 0 (the best this model achieves on that objective) to 1 (what it costs when the other objective is optimized instead). A weight then says how much of each range the desk is willing to trade, independent of units or magnitudes. Alternatives considered:

- *Raw dollars* (no normalization): impact is 6 times the fees, so equal weights are not equal priorities.
- *Divide by a reference cost* (for example P1's fees and impact, or C4's): scales by levels rather than by what the decision can change. A term can be large but barely controllable; dividing by its level then understates its weight.

**Reference values.**"""),
code("""pay = pd.DataFrame({"Fee $/day": [ref["fee_utopia"], ref["fee_nadir"], ref["fee_range"]],
                    "Impact $/day": [ref["impact_utopia"], ref["impact_nadir"], ref["impact_range"]]},
                   index=["Utopia (best over anchors)", "Nadir (worst over anchors)", "Range used to normalize"])
display(pay.round(2))
a = d.groupby("scenario")[["fee", "impact_abs"]].mean().loc[["S1_impact_focused", "S5_fee_focused"]]
display(a.rename(columns={"fee": "Fee $/day", "impact_abs": "Impact $/day"}).round(2))"""),
md("""**Does the normalization change what the weights mean?** Yes. The shifts $F^U, I^U$ change nothing (they add a constant), but the ranges set an exchange rate between dollars. With planner weights $a = \\lambda/R_F$ on fee dollars and $b = (1-\\lambda)/R_I$ on impact dollars, one dollar of fee counts as $a/b$ dollars of impact:"""),
code("""rows = []
for s, lam in man["scenarios"].items():
    if 0 < lam < 1:
        rate = (lam / ref["fee_range"]) / ((1 - lam) / ref["impact_range"])
    else:
        rate = np.inf if lam == 1 else 0.0
    pw = man["planner_weights"][s]
    rows.append(dict(scenario=s, lambda_fee_weight=lam, planner_fee_weight=pw["fee_weight"], planner_impact_weight=pw["impact_weight"], one_fee_dollar_equals_impact_dollars=rate))
lam_star = ref["fee_range"] / (ref["fee_range"] + ref["impact_range"])
display(pd.DataFrame(rows).set_index("scenario").round(3))
print(f"The unweighted C4 objective (fees + impact in dollars) corresponds to λ = R_F / (R_F + R_I) = {lam_star:.3f}")"""),
md("""Because the fee range is small (the fee is hard to move), even λ = 0.25 values a fee dollar at several impact dollars. In a model where fees could be influenced, these weights would push hard toward low-fee plans.

**Limitations and assumptions of the normalization**

- The ranges are daily averages over the 100 anchor days, applied inside every rolling plan. Plans near the close cover fewer intervals than a full day; only the ratio of the weights matters to the minimiser, so this affects nothing here, but it would matter if the ranges varied strongly across the day.
- The fee anchor (λ = 1) is not unique (every plan is optimal), so $F^N - F^U$ reflects the solver's tie-break, not a unique fee-optimal plan.
- Two anchors give a payoff table, not the full Pareto front; for a nonconvex objective, a weighted sum can miss parts of the front.
- Under C4 the normalization cannot change P3's decisions for λ < 1 (Section 1), so it changes how the weights are interpreted, not what P3 does."""),

md("""## 3. Results of the five scenarios"""),
code("""cols = ["fee", "impact_abs", "total_cost", "normalized_fee", "normalized_impact", "weighted_objective",
        "external_shares", "internal_matched", "trading_intervals", "mean_abs_inventory", "peak_abs_inventory",
        "final_inventory", "last2_share_of_volume"]
summary = d.groupby("scenario")[cols].mean().reindex(W.ORDER)
summary.insert(0, "fee_weight_λ", [man["scenarios"][s] for s in W.ORDER])
summary.to_csv(T / "scenario_summary.csv")
summary.round(3)"""),
code("""rows = []
base = d[d.scenario == "S1_impact_focused"].set_index("seed")
for s in W.ORDER[1:]:
    o = d[d.scenario == s].set_index("seed")
    for col in ["total_cost", "fee", "impact_abs"]:
        diff = o[col] - base[col]
        rows.append(dict(scenario=s, metric=col, mean_vs_S1=diff.mean(),
                         ci95_low=diff.mean() - 1.96 * diff.std() / np.sqrt(len(diff)),
                         ci95_high=diff.mean() + 1.96 * diff.std() / np.sqrt(len(diff))))
paired = pd.DataFrame(rows)
paired.to_csv(T / "paired_vs_impact_focused.csv", index=False)
paired.round(2)"""),
code("""W.cost_by_scenario(d)
c4 = final[final.policy == "P3"][["fee", "impact_abs"]].mean()
W.tradeoff(d, c4_ref=(c4.fee, c4.impact_abs))"""),

md("""## 4. Behaviour

Trading intervals per day: see the summary table (`trading_intervals`). The figures show one day and the 100-day averages."""),
code("""W.trading_pattern(iv, seed=1)
W.inventory_profile(iv)
W.volume_profile(iv)"""),

md("""## 5. Validation"""),
code("""checks = {
    "Same 100 days in every scenario": bool(d.groupby("scenario").seed.nunique().eq(100).all()),
    "No trade against the known need (C4)": bool((d.opposite_need_trades == 0).all()),
    "Every day closes flat": bool((d.final_inventory.abs() < 1e-3).all()),
    "Total = fees + absolute impact": bool(np.allclose(d.total_cost, d.fee + d.impact_abs)),
    "All costs nonnegative": bool((d[["fee", "impact_abs"]] >= 0).all().all()),
}
s1 = d[d.scenario == "S1_impact_focused"].set_index("seed").total_cost
c4d = final[final.policy == "P3"].set_index("seed").total_abs
gap = s1 - c4d.loc[s1.index]
checks["S1 matches the final C4 mean within $1/day (same minimiser)"] = bool(abs(gap.mean()) < 1.0)
display(pd.Series(checks, name="passed").to_frame())
print(f"S1 minus final C4: mean {gap.mean():+.2f} $/day; mean absolute day-level gap {gap.abs().mean():.2f} $/day "
      f"({100*(gap.abs()/c4d.loc[s1.index]).mean():.1f}%), largest {gap.abs().max():.0f} $/day")
display(iv.groupby("scenario").solver_status.value_counts(normalize=True).unstack().round(3))"""),
md("""`feasible_local_candidate` means SLSQP hit its iteration limit and P3 kept the best feasible plan it had; `local_converged` means it converged to a local optimum. The share that stops early grows with the fee weight.

**Is the extra cost of S2–S4 a real trade-off or a solver effect?** Mathematically the minimiser is the same as S1's (Section 1). Two checks:

- The S2–S4 differences grow with λ together with the share of solves that stop early. The fee term is constant on the feasible set but not along the path SLSQP takes through infeasible points, so a heavier fee weight worsens the solver's local model.
- Rescaling the weights so that the impact weight is 1 (a positive rescaling, which cannot change the minimiser) does not remove the gap on a 10-day sample, and the gap changes sign between days. A real trade-off would not depend on how the solver behaves."""),
code("""rc = pd.read_csv(T / "rescaled_check.csv")
s1_10 = d[(d.scenario == "S1_impact_focused") & (d.seed <= 10)].set_index("seed").total_cost
tab = []
for s, g in rc.groupby("scenario"):
    g = g.set_index("seed"); o = d[(d.scenario == s) & (d.seed <= 10)].set_index("seed").total_cost
    tab.append(dict(scenario=s, original_weights_minus_S1=(o - s1_10).mean(), rescaled_minus_S1=(g.total_cost - s1_10).mean(),
                    rescaled_share_not_converged=g.not_converged.mean()))
pd.DataFrame(tab).set_index("scenario").round(2)"""),

md("""## 6. Interpretation"""),
code("""S = summary
display(Markdown(f'''
- **The fee weight does not change what P3 should do unless impact is ignored entirely.** Under C4 every plan pays the same fee, so S1–S4 have the same minimiser in theory. S1 matches the final C4 model on average (${S.total_cost.iloc[0]:,.0f}/day); single days differ by about 3% because the nonconvex planner lands in different local optima of similar cost.
- **S2–S4 measure slightly higher: ${S.total_cost.iloc[1]:,.0f}, ${S.total_cost.iloc[2]:,.0f} and ${S.total_cost.iloc[3]:,.0f} per day** (+${S.total_cost.iloc[1]-S.total_cost.iloc[0]:,.0f} to +${S.total_cost.iloc[3]-S.total_cost.iloc[0]:,.0f}), and they trade in a few more intervals ({S.trading_intervals.iloc[1]:.0f}–{S.trading_intervals.iloc[3]:.0f} against {S.trading_intervals.iloc[0]:.0f}). This is the solver, not a trade-off: as the fee weight grows, more solves stop before converging (Section 5) and stay closer to their starting plan, which spreads the need evenly. The practical lesson is to leave the constant fee term out of the C4 planner.
- **S5 (fee-focused) ignores impact and costs much more.** It spreads each remaining need evenly over the remaining intervals and trades in {S.trading_intervals.iloc[4]:.0f} intervals a day. Its fees are slightly lower (${S.fee.iloc[4]:,.0f}/day against ${S.fee.iloc[0]:,.0f}), because steady trading nets a little more with later orders, but its impact is ${S.impact_abs.iloc[4]:,.0f} against ${S.impact_abs.iloc[0]:,.0f}. Its total is ${S.total_cost.iloc[4]:,.0f}/day, {100*(S.total_cost.iloc[4]/S.total_cost.iloc[0]-1):.0f}% above S1.
- **Fees are nearly fixed in this model:** about ${ref["fee_range"]:.0f}/day separates the cheapest and dearest fee outcomes, against ${ref["impact_range"]:,.0f}/day for impact. Fees depend on how much the desk nets, which P3 cannot plan for without a forecast of future orders.
- **For the presentation:** the final C4 model is the right choice for any priority short of ignoring impact. Giving fees more weight cannot lower them in this model, and giving impact no weight raises total cost by a third.
'''))"""),
md("""### Limitations

- **Myopic planner.** P3 plans with the orders it has seen. Its realized fees depend on future arrivals it cannot plan for, so a fee weight cannot steer them. A forecast of future order flow would let the fee term matter.
- **C4 removes the fee lever by design.** With speculation allowed (C1), trades against the need add volume and the fee term would change decisions; that configuration is excluded here on purpose.
- **Nonconvex planner.** Single days vary by about 3% between runs that should be equivalent, so differences of a few percent between scenarios need the paired confidence intervals above.
- **λ = 1 is degenerate.** Its result reflects the solver's starting plan (even split), not a unique optimum.
- **Local optima.** The objective is nonconvex; every plan is feasible and locally optimal, with no global-optimality claim.
- **No price risk.** Holding inventory is free in the model, so priorities about risk cannot be expressed with these two terms.

### Next steps

- Add a forecast of opposite-side arrivals to the plan, so that waiting to net can lower planned fees, then repeat this study.
- Add a third objective (inventory risk) and study the fee–impact–risk trade-off, which is where weights would matter most for a real desk."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = ROOT / "notebooks/weighted_p3_sensitivity.ipynb"
nbf.write(nb, out)
print("wrote", out)
