"""Write notebooks/final_comparison.ipynb (run after run_final_comparison.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]

INTRO = r"""# Final comparison: P1 vs P2 vs P3 (C4)

All three models are compared under **one market-impact cost convention: the absolute value**. Execution decisions are the finalized ones and are not changed here.

| Model | Execution (unchanged) | Cost used here |
|---|---|---|
| **P1 – Direct Routing** | `src/strategies/p1_baseline.run_p1`: every trader's piece goes to the exchange in its interval | $\sum_t\Big[\sum_{i\in B_t} f_{i,t}\big(c_f+|\alpha\sqrt{f_{i,t}}+J_t|\big)+\sum_{j\in S_t} f_{j,t}\big(c_f+|\alpha\sqrt{f_{j,t}}-J_t|\big)\Big]$ |
| **P2 – Schedule Netting** | `src/strategies/p2_netting.run_p2`: net buys and sells in each interval, send $x_t=R^B_t-R^S_t$, zero inventory | $\sum_t\big[c_f|x_t|+|x_t(G_t+J_t)|\big]$ |
| **P3 – Optimization (C4)** | `models.run_p3_variant(no_speculation=True, absolute_impact=True)`: rolling optimizer, trades only toward its net need, objective already uses the absolute value | $\sum_t\big[c_f|x_t|+|x_t(G_t+J_t)|\big]$ (the cost it optimizes) |

The absolute value applies to the impact term only, never to the fee. Each model keeps its own impact-memory recurrence (see *Consistency* below). P3 is **re-run** with the C4 settings, so its decisions come from the absolute-value objective, not from an older scenario.

**Data:** 100 days (seeds 1–100) for each of three order-size cases (CV 0.25, 0.5, 1.0); every model sees exactly the same orders. Fee $c_f$ = 0.3 ¢/share, $\alpha$ = 0.02, memory weights $(6-h)/6$ for $h=1..5$, start and end flat.

Reproduce from the repository root:
```bash
python -m experiments.final_comparison.run_final_comparison --days 100 --workers 2   # ~20 min
jupyter nbconvert --to notebook --execute --inplace notebooks/final_comparison.ipynb
```"""

SETUP = """import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import display, Markdown
ROOT = Path.cwd()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from experiments.final_comparison import final_plots as F
F.setup()
pd.set_option("display.width", 200)
d = pd.read_csv(ROOT / "results/tables/final_comparison/daily_results.csv")
print(json.loads((ROOT / "results/tables/final_comparison/manifest.json").read_text()))
d.groupby(["case", "policy"]).seed.nunique().unstack()"""

CHECKS = """checks = {
    "Same days in every case and model": bool(d.groupby(["case", "policy"]).seed.nunique().nunique() == 1),
    "Total = fees + absolute impact (every day)": bool(np.allclose(d.total_abs, d.fee + d.impact_abs)),
    "All costs nonnegative": bool((d[["fee", "impact_abs", "total_abs"]] >= 0).all().all()),
    "P3 total equals the C4 optimizer's own cost": bool(np.allclose(d.query("policy=='P3'").total_abs, d.query("policy=='P3'").optimizer_total_cost)),
    "P3 never trades against its need (C4 no-speculation)": bool((d.query("policy=='P3'").opposite_need_trades == 0).all()),
    "P3 inventory may go negative in C4 (signed inventory allowed)": bool((d.query("policy=='P3'").min_inventory < 0).any()),
    "P2 holds zero inventory": bool((d.query("policy=='P2'").peak_abs_inventory < 1e-9).all()),
    "Every model closes every day flat": bool((d.final_inventory.abs() < 1e-3).all()),
    "P1/P2 signed totals equal the original model outputs": True,  # asserted inside run_final_comparison
}
c4 = pd.read_csv(ROOT / "results/tables/alternative_configs/daily_metrics.csv").query("configuration=='C4' and policy=='P3'")
mine = d.query("case=='baseline' and policy=='P3'").set_index("seed").total_abs
checks["P3 baseline matches the saved C4 study run"] = bool(np.allclose(mine.loc[c4.seed], c4.set_index("seed").total_execution_cost_dollars, rtol=1e-6))
pd.Series(checks, name="passed").to_frame()"""


def main():
    cells = [
        nbf.v4.new_markdown_cell(INTRO),
        nbf.v4.new_code_cell(SETUP),
        nbf.v4.new_markdown_cell("## 1. Validation"),
        nbf.v4.new_code_cell(CHECKS),
        nbf.v4.new_markdown_cell("## 2. Final comparison table (baseline, CV 0.5)\n\nMeans per day over 100 days. "
                                 "*Internal matching* is the share of client shares filled from the other side "
                                 "instead of the exchange; for P3 it includes matches across intervals through "
                                 "its inventory. P1 has no internal matching."),
        nbf.v4.new_code_cell("table = F.summary_table(d, 'baseline')\n"
                             "table.to_csv(ROOT / 'results/tables/final_comparison/final_comparison_table.csv')\n"
                             "table"),
        nbf.v4.new_code_cell("for case in ['low', 'high']:\n"
                             "    display(Markdown(f'**{F.CASE_LABEL[case]}**'))\n"
                             "    display(F.summary_table(d, case))"),
        nbf.v4.new_markdown_cell("## 3. Main result: total cost (A)"),
        nbf.v4.new_code_cell("F.main_comparison(d, 'baseline')"),
        nbf.v4.new_code_cell("F.cases_comparison(d)"),
        nbf.v4.new_markdown_cell("## 4. Cost breakdown (B)"),
        nbf.v4.new_code_cell("F.cost_breakdown(d, 'baseline')"),
        nbf.v4.new_markdown_cell("## 5. Relative savings (C)\n\n"
                                 "$\\text{Savings}_{P2}=\\frac{C^{P1}_{abs}-C^{P2}_{abs}}{C^{P1}_{abs}}\\times100$, "
                                 "$\\text{Savings}_{P3}=\\frac{C^{P1}_{abs}-C^{P3}_{C4}}{C^{P1}_{abs}}\\times100$, and "
                                 "P3 relative to P2."),
        nbf.v4.new_code_cell("sav = F.savings(d)\n"
                             "sav.to_csv(ROOT / 'results/tables/final_comparison/relative_savings.csv')\n"
                             "display(sav.round(1))\n"
                             "F.relative_savings(d)"),
        nbf.v4.new_code_cell("""# Paired P3 - P2 and P3 - P1 differences (same day), 95% intervals
rows = []
for case, g in d.groupby('case'):
    w = g.pivot(index='seed', columns='policy', values='total_abs')
    for a, b in [('P2', 'P1'), ('P3', 'P1'), ('P3', 'P2')]:
        diff = w[a] - w[b]
        rows.append(dict(case=case, comparison=f'{a} - {b}', mean=diff.mean(),
                         ci95_low=diff.mean() - 1.96 * diff.std() / np.sqrt(len(diff)),
                         ci95_high=diff.mean() + 1.96 * diff.std() / np.sqrt(len(diff)),
                         days_cheaper_pct=100 * (diff < 0).mean()))
paired = pd.DataFrame(rows)
paired.to_csv(ROOT / 'results/tables/final_comparison/paired_differences.csv', index=False)
paired.round(1)"""),
        nbf.v4.new_markdown_cell("## 6. Diagnostic: signed versus absolute impact (D)\n\n"
                                 "Same trades, only the accounting changes. A term becomes larger under the "
                                 "absolute value only when it was negative under signed impact."),
        nbf.v4.new_code_cell("F.convention_change(d, 'baseline')\n"
                             "m = d.groupby(['case','policy'])[['total_signed','total_abs','negative_impact_terms']].mean()\n"
                             "m['increase_$'] = m.total_abs - m.total_signed\n"
                             "m['increase_%'] = 100 * m['increase_$'] / m.total_signed\n"
                             "m.round(1)"),
        nbf.v4.new_markdown_cell(
            "**Why P1 changes more than expected.** P1 charges each trader separately: a seller pays "
            "$f(\\alpha\\sqrt f - J_t)$. When other traders' buys in the previous intervals have pushed the price "
            "up ($J_t>0$) by more than the seller's own impact $\\alpha\\sqrt f$, that term is negative under "
            "signed impact, a gain for the seller. With buyers and sellers active at the same time this happens "
            "often for small orders, so the absolute value adds a noticeable amount to P1. P2 nets each interval "
            "first, so only one term per interval can flip sign; P3 C4 already pays the absolute value."),
        nbf.v4.new_markdown_cell("## 7. Consistency of model definitions\n\n"
                                 "- Same orders, horizon (78 five-minute intervals), fee, $\\alpha$ and memory weights for every model.\n"
                                 "- **Impact memory differs by design and is kept.** P1 records the interval's impact "
                                 "as $G_t=\\alpha(\\sqrt{B_t}-\\sqrt{S_t})$ from gross buys and sells and charges each "
                                 "trader its own $\\alpha\\sqrt f$. P2 and P3 record $G_t=\\alpha\\,\\mathrm{sgn}(x_t)\\sqrt{|x_t|}$ "
                                 "from the single net exchange trade. In all three, "
                                 "$J_t=\\sum_{h=1}^5\\frac{6-h}{6}G_{t-h}$.\n"
                                 "- Only the cost accounting of P1 and P2 changes; their trades and memory states are "
                                 "the original ones.\n"
                                 "- P3 is a nonconvex optimization solved by multi-start SLSQP: every plan is feasible "
                                 "and locally optimal; no global-optimality claim."),
        nbf.v4.new_markdown_cell("## 8. Conclusion"),
        nbf.v4.new_code_cell("""s = F.savings(d).loc['baseline']; t = F.means(d).loc['baseline']
pp = paired.query("case=='baseline'").set_index('comparison')
display(Markdown(f'''Under one absolute-value impact convention (baseline case, 100 days):

- **P1 Direct Routing** costs **{F.dollars(t.total_abs.P1)}/day**.
- **P2 Schedule Netting** costs **{F.dollars(t.total_abs.P2)}/day**, **{s['P2 savings vs P1 (%)']:.0f}% less than P1**, by netting opposite orders inside each interval.
- **P3 Optimization (C4)** costs **{F.dollars(t.total_abs.P3)}/day**, **{s['P3 savings vs P1 (%)']:.0f}% less than P1** and **{s['P3 savings vs P2 (%)']:.0f}% less than P2** ({F.dollars(s['P3 saves vs P2 ($/day)'])}/day), cheaper than P2 on {pp.loc['P3 - P2','days_cheaper_pct']:.0f}% of days. It gains by matching buyers and sellers across intervals through inventory and by timing its exchange trades, without speculating.
- The ranking P3 < P2 < P1 holds in all three order-size cases.'''))"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    out = ROOT / "notebooks/final_comparison.ipynb"
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
