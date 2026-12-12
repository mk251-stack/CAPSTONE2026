"""Create the result notebooks for the four-configuration P1/P2/P3 study."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "configurations"
OUT.mkdir(parents=True, exist_ok=True)

SETUP = r'''from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path.cwd().resolve()
while not (ROOT/"results/tables/alternative_configs/daily_metrics.csv").exists() and ROOT!=ROOT.parent:
    ROOT=ROOT.parent
DATA=ROOT/"results/tables/alternative_configs"
daily=pd.read_csv(DATA/"daily_metrics.csv")
intervals=pd.read_csv(DATA/"interval_results.csv")
summary=pd.read_csv(DATA/"summary_statistics.csv")
attr=pd.read_csv(DATA/"negative_impact_attribution.csv")
import sys
sys.path.insert(0,str(ROOT))
from experiments.alternative_configs import plots
plots.setup(ROOT, FIG_GROUP)
COLORS=plots.COLORS
POLICIES=["P1","P2","P3"]
def matched_rows(cfg):
    d=daily[daily.configuration==cfg].copy()
    i=intervals[intervals.configuration==cfg].copy()
    d["display_configuration"]=cfg
    i["display_configuration"]=cfg
    return d,i
'''

CONFIG_TEXT = {
    "C1": ("Original formulation", "P1 and P2 are the original models. P3 may hold signed (positive or negative) inventory and trade on the exchange without restriction."),
    "C2": ("Nonnegative inventory", "P3 must keep I_t >= 0 after every interval. P2 already holds zero inventory, so the constraint is automatically satisfied. P1 is unchanged."),
    "C3": ("No speculative external trading", "P3 may only trade in the direction that reduces its known net execution need X_t (x_t * X_t >= 0). P2 only ever executes the residual net demand of the interval, so the rule is redundant for P2. P1 is unchanged."),
    "C4": ("No speculation + absolute combined impact", "C3 restrictions plus an impact cost of |x_t(G_t+J_t)|/100 for P2 and P3 (absolute value of the combined term, not of each part). Signed G_t, J_t and the five-interval memory are unchanged. P3 optimizes this cost; P2 changes only its reported cost, not its trades. P1 is unchanged."),
}


def config_nb(cfg):
    title,description=CONFIG_TEXT[cfg]
    md=f'''# {cfg}: {title}

{description}

## Policy definitions

Inventory after each external action is `I_t = I_(t-1) - filled_buy_t + filled_sell_t + x_t`; exchange buys are positive. All policies use the same 100 order-flow days (seeds 1–100), parameters and deadlines.

- **P1:** original direct routing (`src/strategies/p1_baseline.py`), identical in every configuration.
- **P2:** original same-interval netting (`src/strategies/p2_netting.py`): match buys and sells inside each interval and send `x_t = B_t - S_t` to the exchange, so `I_t = 0` every interval. No inventory carry in any configuration.
- **P3:** rolling-horizon optimizer that fills the same scheduled pieces as P1/P2 but chooses when to trade the net need on the exchange, so it can carry inventory between intervals. C1 uses the source L-BFGS-B planner; C2–C4 use constrained SLSQP. Solutions are local optima.

The supplied baseline PDF's P1 pseudocode is fees-only; the checked-in P1 code also charges impact and is kept unchanged. See `docs/alternative_configs/model_audit.md`.
'''
    cells=[nbf.v4.new_markdown_cell(md),nbf.v4.new_code_cell(f'FIG_GROUP="{cfg}"\n'+SETUP),
      nbf.v4.new_code_cell(f'''cfg="{cfg}"
d,i=matched_rows(cfg)
display(d.groupby("policy")[["total_execution_cost_dollars","fee_dollars","current_impact_cost_dollars","historical_impact_cost_dollars","absolute_total_impact_penalty_dollars","mean_absolute_inventory","peak_absolute_inventory","external_gross_volume","external_net_volume","terminal_inventory"]].agg(["mean","std","min","max"]).round(2))
display(pd.read_csv(DATA/"paired_differences.csv").query("comparison.str.startswith('{cfg}_')",engine="python")[ ["comparison","metric","mean_difference","ci95_low","ci95_high"] ].query("metric == 'total_execution_cost_dollars'").round(2))
if cfg=="C1":
    display(daily[(daily.configuration=="C1_arrival_ref")&(daily.policy=="P3")][["total_execution_cost_dollars","historical_impact_cost_dollars","mean_absolute_inventory","peak_absolute_inventory","external_gross_volume"]].mean().to_frame("Reference: source P3 with arrival fills"))'''),
      nbf.v4.new_markdown_cell("## Cost components and daily variation\n\nSigned historical-impact costs can be negative. In C4, the true P2/P3 impact objective is the absolute combined penalty; separate signed components are diagnostics."),
      nbf.v4.new_code_cell('''plots.cost_distributions(d,cfg)
if cfg=="C4":
    display(d.groupby("policy")[["signed_total_impact_cost_dollars","absolute_total_impact_penalty_dollars","total_execution_cost_dollars"]].mean().round(2))'''),
      nbf.v4.new_markdown_cell("## Inventory trajectory and exposure"),
      nbf.v4.new_code_cell('''plots.inventory_single(i,cfg,1)
plots.inventory_boxes(d,cfg)
display(d.groupby("policy")[["mean_inventory","mean_absolute_inventory","minimum_inventory","maximum_inventory","peak_absolute_inventory","terminal_inventory","negative_inventory_intervals"]].mean().round(2))'''),
      nbf.v4.new_markdown_cell("## External execution volume"),
      nbf.v4.new_code_cell('''plots.trade_pattern(i,1,f" — {plots.CONFIG_NAMES[cfg]}",name="04_trade_pattern_seed1")
display(d.groupby("policy")[["external_buy_volume","external_sell_volume","external_gross_volume","external_net_volume","intervals_with_external_trading","internal_matching_volume_one_side","net_internalized_volume_one_side"]].mean().round(1))'''),
      nbf.v4.new_markdown_cell("## Signed impact memory and cost by interval\n\n`G_t` is the current signed impact state; `J_t` is the decayed signed state carried from prior intervals. Negative historical cost is a realized accounting offset, not by itself evidence of speculation."),
      nbf.v4.new_code_cell('''plots.impact_memory(i,1,f" — {plots.CONFIG_NAMES[cfg]}",name="05_impact_memory_seed1")
plots.mean_impact_profile(i,cfg)'''),
      nbf.v4.new_markdown_cell("## Feasibility and interpretation"),
      nbf.v4.new_code_cell(f'''display(d.groupby("policy").agg(days=("seed","nunique"),max_abs_terminal=("terminal_inventory",lambda x:x.abs().max()),max_unfilled=("unfulfilled_quantity","max"),days_with_negative_inventory=("negative_inventory_intervals",lambda x:(x>0).sum()),days_with_opposite_need=("opposite_need_volume",lambda x:(x>0).sum())))
if cfg in ["C3","C4"]:
    display(d.groupby("policy")[["opposite_need_volume","opposite_need_trade_intervals"]].sum())
if cfg=="C4":
    print("P2 trades exactly as in C1-C3; C4 changes only its reported impact cost.")
display(d[d.policy=="P3"][["seed","solver_status_counts","solver_seconds","solver_iterations"]].head())''')]
    if cfg=="C1":
        cells.insert(2,nbf.v4.new_markdown_cell("All P3 rows fill customer orders on the same schedule as P1/P2. The source P3 with arrival fills is shown once as a reference; it is not used in the comparisons."))
    if cfg=="C2":
        cells.insert(2,nbf.v4.new_markdown_cell("P2 holds zero inventory in every interval, so `I_t >= 0` is automatically satisfied and its results equal C1."))
    if cfg=="C3":
        cells.insert(2,nbf.v4.new_markdown_cell("P2 only executes the interval's residual net demand `B_t - S_t`, which is its known need, so it can never trade against it. Its C3 path equals C1 exactly."))
    if cfg=="C4":
        cells.insert(2,nbf.v4.new_markdown_cell("P2's trades are the same as in C1–C3. Only its impact cost changes, to `|x_t(G_t+J_t)|/100`; P3 re-optimizes with that cost."))
    name=f"P1_P2_P3_Configuration_{cfg[-1]}_{['','Original_Formulation','Nonnegative_Inventory','No_Speculation','Absolute_Impact'][int(cfg[-1])]}.ipynb"
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),OUT/name)


def overall_nb():
    md="""# P1/P2/P3 comparison across four configurations

P1 and P2 are the original models in every configuration; only P3's rules change. P2 nets each interval and holds no inventory, so the C2 inventory floor and the C3 no-speculation rule are automatically satisfied for it, and C4 changes only its reported cost. The main question is how much P3's ability to time its exchange trades (and carry inventory) saves over same-interval netting under each set of rules.

See `docs/alternative_configs/executive_summary.md` for the findings and `docs/alternative_configs/negative_historical_impact.md` for why P3's historical impact goes negative in C1."""
    cells=[nbf.v4.new_markdown_cell(md),nbf.v4.new_code_cell('FIG_GROUP="overall"\n'+SETUP),
      nbf.v4.new_markdown_cell("## Mean outcomes by policy and configuration"),
      nbf.v4.new_code_cell('''primary=[]; primary_iv=[]
for cfg in ["C1","C2","C3","C4"]:
    d,i=matched_rows(cfg); primary.append(d); primary_iv.append(i)
primary=pd.concat(primary,ignore_index=True); primary_iv=pd.concat(primary_iv,ignore_index=True)
metrics=["total_execution_cost_dollars","fee_dollars","current_impact_cost_dollars","historical_impact_cost_dollars","absolute_total_impact_penalty_dollars","external_gross_volume","internal_matching_volume_one_side","net_internalized_volume_one_side","mean_absolute_inventory","max_inventory","peak_absolute_inventory","terminal_inventory"]
display(primary.groupby(["display_configuration","policy"])[metrics].mean().round(2))
paired=pd.read_csv(DATA/"paired_differences.csv")
display(paired[paired.metric.isin(["total_execution_cost_dollars","historical_impact_cost_dollars","mean_absolute_inventory","external_gross_volume"])].round(2))'''),
      nbf.v4.new_markdown_cell("## How much does P3 save over P2?\n\nPaired estimate: P3 minus P2 on the same day. Negative values favour P3. 95% intervals over the 100 common days."),
      nbf.v4.new_code_cell('''pairs=paired[(paired.metric=="total_execution_cost_dollars") & paired.comparison.str.contains("P3_vs_P2")].copy()
plots.paired_advantage(pairs,primary)
display(pairs[["comparison","n","mean_difference","ci95_low","ci95_high","min_difference","max_difference"]].round(2))'''),
      nbf.v4.new_markdown_cell("## Cost, inventory, and trading volume"),
      nbf.v4.new_code_cell('''plots.total_cost(primary)
plots.cost_components(primary)
plots.external_volume(primary)'''),
      nbf.v4.new_markdown_cell("## Inventory trajectories and exposure"),
      nbf.v4.new_code_cell('''plots.inventory_exposure(primary)
plots.inventory_paths(primary_iv,1)
plots.inventory_profile(primary_iv)'''),
      nbf.v4.new_markdown_cell("## External trade paths"),
      nbf.v4.new_code_cell('''for cfg,tag in [("C1","08a"),("C3","08b")]:
    plots.trade_pattern(primary_iv[primary_iv.display_configuration==cfg],1,f" — {plots.CONFIG_NAMES[cfg]}",name=f"{tag}_trade_pattern_{cfg}_seed1")'''),
      nbf.v4.new_markdown_cell("## Current and historical impact"),
      nbf.v4.new_code_cell('''for cfg,tag in [("C1","09a"),("C3","09b")]:
    plots.impact_memory(primary_iv[primary_iv.display_configuration==cfg],1,f" — {plots.CONFIG_NAMES[cfg]}",name=f"{tag}_impact_memory_{cfg}_seed1")
plots.impact_by_config(primary)'''),
      nbf.v4.new_markdown_cell("## Limitations\n\nP3 is nonconvex; every P3 result is a local optimum (L-BFGS-B in C1, multi-start SLSQP in C2–C4), not a proven global optimum. Small differences (well under 1% of cost) appear between machines. In C4 the signed components are diagnostics and do not add up to the absolute combined-impact charge.")]
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),OUT/"P1_P2_P3_Overall_Comparison.ipynb")


def negative_nb():
    md="""# Why P3's historical impact goes negative in C1

The historical-impact cost of an interval is `x_t * J_t / 100`, where `J_t` is the decayed signed impact left by the desk's own trades in the previous five intervals. It is negative whenever the desk trades against that leftover impact: selling while its earlier buys still hold the price up, or buying while earlier sells hold it down.

This notebook measures how often each policy does that, splits the amount earned back into need-aligned trades (normal timing) and trades opposite to the known need (speculative), and shows what the C3 rule and the C4 absolute penalty change. The written analysis is `docs/alternative_configs/negative_historical_impact.md`."""
    cells=[nbf.v4.new_markdown_cell(md),nbf.v4.new_code_cell('FIG_GROUP="negative_impact"\n'+SETUP+'''examples=pd.read_csv(DATA/"negative_impact_examples.csv")
memory=pd.read_csv(DATA/"memory_definition_check.csv")'''),
      nbf.v4.new_markdown_cell("## Paid versus earned-back historical impact"),
      nbf.v4.new_code_cell('''plots.negative_impact_decomposition(attr)
cols=["configuration","policy","historical_net","historical_positive_gross","historical_negative_gross","aligned_historical_negative","opposite_historical_negative","opposite_share_of_negative_historical_pct","pct_volume_against_J","pct_volume_opposite_need","opposite_reversed_within_5_pct"]
display(attr[attr.configuration.isin(["C1","C2","C3","C4"])][cols].round(1))'''),
      nbf.v4.new_markdown_cell("## Where does the opposite-side J come from?\n\nFor need-aligned P3 trades that earn impact back, `J` is split into the part left by earlier opposite-need trades and the part left by earlier need-aligned trades. The first part is a set-up created by speculation; the second is ordinary timing after the need changed sign."),
      nbf.v4.new_code_cell('''display(attr[attr.policy=="P3"][["configuration","aligned_historical_negative","aligned_negative_from_opp_memory","aligned_negative_from_aligned_memory"]].round(1))'''),
      nbf.v4.new_markdown_cell("## Representative examples"),
      nbf.v4.new_code_cell('''plots.negative_impact_examples(examples)
display(examples.round(2))'''),
      nbf.v4.new_markdown_cell("## Time of day (C1)"),
      nbf.v4.new_code_cell('''d,i=matched_rows("C1")
plots.mean_impact_profile(i,"C1",name="04_impact_cost_by_interval_C1")'''),
      nbf.v4.new_markdown_cell("## Impact-memory definitions\n\nAll policies use the same weights (5/6 … 1/6 over five intervals) and `J_t` is recomputed exactly from the recorded `G` path. The difference is in `G` itself: P1 records `G_t = α(√B_t − √S_t)` from its gross buys and sells, while P2 and P3 record `G_t = α·sgn(x_t)·√|x_t|` from the single net exchange trade."),
      nbf.v4.new_code_cell('''display(memory)'''),
      nbf.v4.new_markdown_cell("## What C4 changes"),
      nbf.v4.new_code_cell('''plots.combined_impact_sign(attr[attr.configuration.isin(["C1","C2","C3","C4"])])''')]
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),OUT/"P3_Negative_Historical_Impact.ipynb")


if __name__=="__main__":
    # Remove the outdated C1 artifact name from the first, mismatched design.
    (OUT/"P1_P2_P3_Configuration_1_Current_Models.ipynb").unlink(missing_ok=True)
    for configuration in CONFIG_TEXT:
        config_nb(configuration)
    overall_nb()
    negative_nb()
    print("Created six configuration notebooks:", OUT)
