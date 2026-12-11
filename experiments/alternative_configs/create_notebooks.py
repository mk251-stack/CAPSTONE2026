"""Create five result notebooks for the matched-assumption P1/P2/P3 study."""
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
speculation=pd.read_csv(DATA/"speculation_impact_attribution.csv")
COLORS={"P1":"#4C78A8","P2":"#F2A541","P3":"#4B8B72"}
POLICIES=["P1","P2","P3"]
def matched_rows(cfg):
    if cfg=="C1":
        d=pd.concat([daily[(daily.configuration=="C1")&(daily.policy.isin(["P1","P2"]))],
                     daily[(daily.configuration=="C1_schedule")&(daily.policy=="P3")]],ignore_index=True)
        i=pd.concat([intervals[(intervals.configuration=="C1")&(intervals.policy.isin(["P1","P2"]))],
                     intervals[(intervals.configuration=="C1_schedule")&(intervals.policy=="P3")]],ignore_index=True)
    else:
        d=daily[daily.configuration==cfg].copy()
        i=intervals[intervals.configuration==cfg].copy()
    d["display_configuration"]=cfg
    i["display_configuration"]=cfg
    return d,i
def inventory_path(i,seed=1,title=None):
    z=i[i.seed==seed]
    fig,ax=plt.subplots(figsize=(9,4))
    for p in POLICIES:
        q=z[z.policy==p]
        if len(q): ax.plot(q.interval,q.inventory_end/1000,label=p,color=COLORS[p])
    ax.axhline(0,color="#444",lw=.8)
    ax.set(xlabel="Five-minute interval",ylabel="Inventory (thousand shares)",title=title or f"Inventory path, seed {seed}")
    ax.legend(frameon=False,ncol=3); fig.tight_layout(); plt.show()
'''

CONFIG_TEXT = {
    "C1": ("Unrestricted inventory", "Both experimental P2 and P3 allow positive and negative inventory and have no no-speculation restriction. The primary C1 P3 row uses the same scheduled customer fills as P2; the exact arrival-fill P3 result is shown separately as a source reference."),
    "C2": ("Nonnegative inventory", "Experimental P2 and P3 both enforce I_t >= 0 after each interval's external action and close flat. Neither has a no-speculation restriction. P2 buys only as needed to remove a deficit created by current fills."),
    "C3": ("No speculative external trading", "Both policies allow signed inventory and both obey x_t * X_t >= 0, where X_t is the desk's currently known signed net execution need. The restriction is redundant for equal-split P2; P3 retains timing optimization within the sign rule."),
    "C4": ("No speculation + absolute combined impact", "C3 constraints plus fee + |x_t(G_t+J_t)|/100 for P2 and P3. Signed G_t, J_t, and memory decay are preserved. P2's rule does not optimize this cost, so C4 changes P2's reported score, not its trades."),
}


def config_nb(cfg):
    title,description=CONFIG_TEXT[cfg]
    md=f'''# {cfg}: {title}

{description}

## Matched policy definitions

Inventory after each external action is `I_t = I_(t-1) - filled_buy_t + filled_sell_t + x_t`; external buys are positive. All policies use the same orders, initial inventory, deadlines, and impact-memory parameters.

- **P1:** unchanged direct-routing source implementation.
- **Experimental P2:** same-interval internal matching; split the currently known signed net need evenly across the remaining intervals, then force terminal inventory to zero. This is a separate heuristic extension; the original immediate-execution `run_p2` is preserved and reported as a reference.
- **Experimental P3:** rolling-horizon optimizer using the same fills and feasibility assumptions, with its own optimized timing decisions.

All four comparisons use 100 common-random-number days (seeds 1–100). In C1, the exact arrival-fill P3 source result is secondary; the primary P2/P3 comparison uses schedule-fill P3. The supplied baseline PDF's P1 pseudocode is fees-only; the checked-in P1 code also includes impact, and is preserved unchanged. See `docs/alternative_configs/model_audit.md`.
'''
    cells=[nbf.v4.new_markdown_cell(md),nbf.v4.new_code_cell(SETUP),
      nbf.v4.new_code_cell(f'''cfg="{cfg}"
d,i=matched_rows(cfg)
display(d.groupby("policy")[["total_execution_cost_dollars","fee_dollars","current_impact_cost_dollars","historical_impact_cost_dollars","absolute_total_impact_penalty_dollars","mean_absolute_inventory","peak_absolute_inventory","external_gross_volume","external_net_volume","terminal_inventory"]].agg(["mean","std","min","max"]).round(2))
display(pd.read_csv(DATA/"paired_differences.csv").query("comparison.str.startswith('{cfg}_')",engine="python")[ ["comparison","metric","mean_difference","ci95_low","ci95_high"] ].query("metric == 'total_execution_cost_dollars'").round(2))
if cfg=="C1":
    display(daily[(daily.configuration=="C1")&(daily.policy=="P3")][["total_execution_cost_dollars","historical_impact_cost_dollars","mean_absolute_inventory","peak_absolute_inventory","external_gross_volume"]].mean().to_frame("C1 arrival-fill P3 source reference"))'''),
      nbf.v4.new_markdown_cell("## Cost components and daily variation\n\nSigned historical-impact costs can be negative. In C4, the true P2/P3 impact objective is the absolute combined penalty; separate signed components are diagnostics."),
      nbf.v4.new_code_cell('''fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,metric,label in zip(axs,["fee_dollars","current_impact_cost_dollars","historical_impact_cost_dollars"],["Fees","Current impact","Historical impact"]):
    vals=[d.loc[d.policy==p,metric] for p in POLICIES]
    ax.boxplot(vals,tick_labels=POLICIES,showfliers=False)
    ax.axhline(0,color="#444",lw=.7); ax.set_title(label); ax.set_ylabel("Dollars/day")
fig.suptitle(f"{cfg}: cost-component distributions"); fig.tight_layout(); plt.show()
fig,ax=plt.subplots(figsize=(7,4))
ax.boxplot([d.loc[d.policy==p,"total_execution_cost_dollars"] for p in POLICIES],tick_labels=POLICIES,showfliers=False)
ax.set(ylabel="Total dollars/day",title=f"{cfg}: total execution cost"); fig.tight_layout(); plt.show()
if cfg=="C4":
    display(d.groupby("policy")[["signed_total_impact_cost_dollars","absolute_total_impact_penalty_dollars","total_execution_cost_dollars"]].mean().round(2))'''),
      nbf.v4.new_markdown_cell("## Inventory trajectory and exposure"),
      nbf.v4.new_code_cell('''inventory_path(i,1,title=f"{cfg}: inventory path, seed 1")
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,metric,label in zip(axs,["mean_absolute_inventory","peak_absolute_inventory"],["Mean |inventory|","Peak |inventory|"]):
    ax.boxplot([d.loc[d.policy==p,metric] for p in POLICIES],tick_labels=POLICIES,showfliers=False)
    ax.set(ylabel="Shares",title=label)
fig.tight_layout(); plt.show()
display(d.groupby("policy")[["minimum_inventory","maximum_inventory","terminal_inventory","negative_inventory_intervals","positive_inventory_intervals"]].mean().round(2))'''),
      nbf.v4.new_markdown_cell("## External execution volume"),
      nbf.v4.new_code_cell('''z=i[i.seed==1]
fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True)
for p in POLICIES:
    q=z[z.policy==p]
    axs[0].plot(q.interval,q.external_net_volume/1000,label=p,color=COLORS[p])
    axs[1].plot(q.interval,q.external_gross_volume/1000,label=p,color=COLORS[p])
axs[0].axhline(0,color="#444",lw=.7); axs[0].set_ylabel("Net trade (thousand shares)")
axs[1].set(xlabel="Interval",ylabel="Gross trade (thousand shares)")
axs[0].legend(frameon=False,ncol=3); fig.suptitle(f"{cfg}: external trading, seed 1"); fig.tight_layout(); plt.show()
display(d.groupby("policy")[["external_buy_volume","external_sell_volume","external_gross_volume","external_net_volume","intervals_with_external_trading","internal_matching_volume_one_side"]].mean().round(1))'''),
      nbf.v4.new_markdown_cell("## Signed impact memory and cost by interval\n\n`G_t` is the current signed impact state; `J_t` is the decayed signed state carried from prior intervals. Negative historical cost is a realized accounting offset, not by itself evidence of speculation."),
      nbf.v4.new_code_cell('''z=i[i.seed==1]
fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True)
for p in POLICIES:
    q=z[z.policy==p]
    axs[0].plot(q.interval,q.impact_current_state,label=f"{p} current G",color=COLORS[p])
    axs[0].plot(q.interval,q.impact_historical_state,label=f"{p} historical J",color=COLORS[p],linestyle="--")
    axs[1].plot(q.interval,q.historical_impact_cost,label=p,color=COLORS[p])
axs[0].set_ylabel("Impact state (cents/share)"); axs[0].legend(frameon=False,ncol=3,fontsize=8)
axs[1].axhline(0,color="#444",lw=.7); axs[1].set(xlabel="Interval",ylabel="Historical-impact cost ($)")
fig.suptitle(f"{cfg}: signed impact memory, seed 1"); fig.tight_layout(); plt.show()
mean_cost=i.groupby(["policy","interval"])[["current_impact_cost","historical_impact_cost"]].mean().reset_index()
fig,axs=plt.subplots(1,2,figsize=(11,4))
for p in POLICIES:
    q=mean_cost[mean_cost.policy==p]
    axs[0].plot(q.interval,q.current_impact_cost,label=p,color=COLORS[p])
    axs[1].plot(q.interval,q.historical_impact_cost,label=p,color=COLORS[p])
for ax,label in zip(axs,["Current impact","Historical impact"]):
    ax.axhline(0,color="#444",lw=.7); ax.set(xlabel="Interval",ylabel="Mean dollars per interval",title=label); ax.legend(frameon=False,ncol=3)
fig.suptitle(f"{cfg}: mean impact contribution over 100 days"); fig.tight_layout(); plt.show()'''),
      nbf.v4.new_markdown_cell("## Feasibility and interpretation"),
      nbf.v4.new_code_cell(f'''display(d.groupby("policy").agg(days=("seed","nunique"),max_abs_terminal=("terminal_inventory",lambda x:x.abs().max()),max_unfilled=("unfulfilled_quantity","max"),days_with_negative_inventory=("negative_inventory_intervals",lambda x:(x>0).sum()),days_with_opposite_need=("opposite_need_volume",lambda x:(x>0).sum())))
if cfg in ["C3","C4"]:
    display(d.groupby("policy")[["opposite_need_volume","opposite_need_trade_intervals"]].sum())
if cfg=="C4":
    print("P2 uses the same equal-split decisions as C3; C4 changes P2 cost scoring only.")
display(d[d.policy=="P3"][["seed","solver_status_counts","solver_seconds","solver_iterations"]].head())''')]
    if cfg=="C1":
        cells.insert(2,nbf.v4.new_markdown_cell("**Primary C1 comparison:** the tables and charts below use P1/P2 from C1 and schedule-fill P3 from `C1_schedule`. The exact arrival-fill P3 source output is displayed separately."))
    if cfg=="C3":
        cells.insert(2,nbf.v4.new_markdown_cell("P2's no-speculation check is redundant by construction: every equal-split trade has the sign of its current known net need. Its C1 and C3 execution path should therefore match exactly."))
    if cfg=="C4":
        cells.insert(2,nbf.v4.new_markdown_cell("P2's C4 execution path is unchanged from C3 because P2 is a fixed heuristic. The absolute-impact objective changes P2's reported cost only."))
    name=f"P1_P2_P3_Configuration_{cfg[-1]}_{['','Unrestricted_Inventory','Nonnegative_Inventory','No_Speculation','Absolute_Impact'][int(cfg[-1])]}.ipynb"
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),OUT/name)


def overall_nb():
    md="""# P1/P2/P3 matched-assumption comparison

The main question is how much the P3 optimizer improves on the P2 equal-split execution heuristic when they have the same inventory permissions and trading restrictions. C1 uses P1/P2 rows from C1 and schedule-fill P3 from `C1_schedule`; C2–C4 compare rows from the matching configuration. The exact arrival-fill P3 source result is retained separately.

The original P1/P2/P3 source implementations remain unchanged. Experimental P2 is a separate schedule-aware carry heuristic that internally nets same-interval orders, splits known signed need evenly over remaining intervals, and closes flat. C4 changes P2's reported cost, not its decisions. C4 P3 optimizes the absolute combined-impact objective. See `docs/alternative_configs/model_audit.md` for assumptions and limits."""
    cells=[nbf.v4.new_markdown_cell(md),nbf.v4.new_code_cell(SETUP),
      nbf.v4.new_markdown_cell("## Mean outcomes by policy and configuration"),
      nbf.v4.new_code_cell('''primary=[]; primary_iv=[]
for cfg in ["C1","C2","C3","C4"]:
    d,i=matched_rows(cfg); primary.append(d); primary_iv.append(i)
primary=pd.concat(primary,ignore_index=True); primary_iv=pd.concat(primary_iv,ignore_index=True)
metrics=["total_execution_cost_dollars","fee_dollars","current_impact_cost_dollars","historical_impact_cost_dollars","absolute_total_impact_penalty_dollars","mean_absolute_inventory","peak_absolute_inventory","external_gross_volume","external_net_volume","terminal_inventory"]
display(primary.groupby(["display_configuration","policy"])[metrics].mean().round(2))
paired=pd.read_csv(DATA/"paired_differences.csv")
display(paired[paired.metric.isin(["total_execution_cost_dollars","historical_impact_cost_dollars","mean_absolute_inventory","peak_absolute_inventory","external_gross_volume"])].round(2))
display(speculation[["configuration","opposite_need_volume","opposite_share_of_external_volume_pct_ratio_of_means","historical_impact_net","opposite_historical_net","opposite_historical_negative_gross","opposite_share_of_gross_negative_historical_pct"]].round(2))
source_ref=pd.read_csv(DATA/"p2_source_reference_daily.csv")
display(source_ref[["total_execution_cost_dollars","mean_absolute_inventory","external_gross_volume"]].mean().to_frame("Untouched source P2: immediate netting"))'''),
      nbf.v4.new_markdown_cell("## Does optimization lower cost relative to the heuristic?\n\nThe paired estimate is P3 minus P2 on the same seed. Negative values favor P3. C1 uses schedule-fill P3. Confidence intervals are paired 95% intervals across the 100 common scenarios."),
      nbf.v4.new_code_cell('''pairs=paired[(paired.metric=="total_execution_cost_dollars") & paired.comparison.str.contains("P3.*P2")].copy()
fig,ax=plt.subplots(figsize=(8,4))
labels=[name.split("_")[0] for name in pairs.comparison]
ax.bar(np.arange(len(pairs)),pairs.mean_difference,color=["#4B8B72" if x<0 else "#C44E52" for x in pairs.mean_difference])
ax.errorbar(np.arange(len(pairs)),pairs.mean_difference,yerr=[pairs.mean_difference-pairs.ci95_low,pairs.ci95_high-pairs.mean_difference],fmt="none",ecolor="#222",capsize=3)
ax.axhline(0,color="#444",lw=.8); ax.set_xticks(np.arange(len(pairs)),labels); ax.set(ylabel="Paired P3 minus P2 cost ($/day)",title="Optimization advantage by configuration"); fig.tight_layout(); plt.show()
display(pairs[["comparison","n","mean_difference","ci95_low","ci95_high","min_difference","max_difference"]].round(2))'''),
      nbf.v4.new_markdown_cell("## Cost, inventory, and trading volume"),
      nbf.v4.new_code_cell('''fig,axs=plt.subplots(1,3,figsize=(14,4))
for ax,metric,title in zip(axs,["total_execution_cost_dollars","mean_absolute_inventory","external_gross_volume"],["Mean total cost","Mean |inventory|","External gross volume"]):
    g=primary.groupby(["display_configuration","policy"])[metric].mean().unstack().reindex(["C1","C2","C3","C4"])
    g.plot(kind="bar",ax=ax,color=[COLORS[p] for p in g.columns],legend=False)
    ax.set(title=title,ylabel="Dollars/day" if "cost" in metric else "Shares/day")
axs[-1].legend(title="Policy",frameon=False); fig.tight_layout(); plt.show()
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,metric,title in zip(axs,["fee_dollars","current_impact_cost_dollars"],["Fees","Current impact"]):
    g=primary.groupby(["display_configuration","policy"])[metric].mean().unstack().reindex(["C1","C2","C3","C4"])
    g.plot(kind="bar",ax=ax,color=[COLORS[p] for p in g.columns]); ax.set(title=title,ylabel="Dollars/day")
fig.tight_layout(); plt.show()
g=primary.groupby(["display_configuration","policy"]).historical_impact_cost_dollars.mean().unstack().reindex(["C1","C2","C3","C4"])
fig,ax=plt.subplots(figsize=(8,4)); g.plot(kind="bar",ax=ax,color=[COLORS[p] for p in g.columns]); ax.axhline(0,color="#444",lw=.7); ax.set(ylabel="Signed historical impact ($/day)",title="Historical-impact contribution"); fig.tight_layout(); plt.show()'''),
      nbf.v4.new_markdown_cell("## Inventory trajectories and exposure"),
      nbf.v4.new_code_cell('''fig,ax=plt.subplots(figsize=(10,4))
for cfg,ls in zip(["C1","C2","C3","C4"],["-","--","-.",":"]):
    q=primary_iv[(primary_iv.display_configuration==cfg)&(primary_iv.seed==1)]
    for p in ["P2","P3"]:
        z=q[q.policy==p]; ax.plot(z.interval,z.inventory_end/1000,color=COLORS[p],linestyle=ls,label=f"{p} {cfg}")
ax.axhline(0,color="#444",lw=.7); ax.set(xlabel="Interval",ylabel="Inventory (thousand shares)",title="P2/P3 inventory paths, seed 1"); ax.legend(ncol=4,fontsize=8,frameon=False); fig.tight_layout(); plt.show()
fig,axs=plt.subplots(1,2,figsize=(12,4))
for ax,metric,title in zip(axs,["mean_absolute_inventory","peak_absolute_inventory"],["Mean absolute inventory","Peak absolute inventory"]):
    vals=[]; labels=[]
    for cfg in ["C1","C2","C3","C4"]:
        for p in ["P2","P3"]:
            vals.append(primary[(primary.display_configuration==cfg)&(primary.policy==p)][metric]); labels.append(f"{p} {cfg}")
    ax.boxplot(vals,tick_labels=labels,showfliers=False); ax.set(ylabel="Shares/day",title=title)
    ax.tick_params(axis="x",rotation=35)
fig.tight_layout(); plt.show()'''),
      nbf.v4.new_markdown_cell("## External trade paths and volume"),
      nbf.v4.new_code_cell('''q=primary_iv[(primary_iv.display_configuration=="C1")&(primary_iv.seed==1)]
fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
for p in POLICIES:
    z=q[q.policy==p]; axs[0].plot(z.interval,z.external_net_volume/1000,label=p,color=COLORS[p]); axs[1].plot(z.interval,z.external_gross_volume/1000,label=p,color=COLORS[p])
axs[0].axhline(0,color="#444",lw=.7); axs[0].set_ylabel("Net trade (thousand shares)"); axs[1].set(xlabel="Interval",ylabel="Gross trade (thousand shares)"); axs[0].legend(frameon=False,ncol=3)
fig.suptitle("C1 external trade paths, seed 1"); fig.tight_layout(); plt.show()
g=primary.groupby(["display_configuration","policy"])[["external_buy_volume","external_sell_volume"]].mean()
g.plot(kind="bar",figsize=(10,4),color=["#4C78A8","#E39C37"]); plt.ylabel("Shares/day"); plt.title("Mean external buys and sells"); plt.tight_layout(); plt.show()'''),
      nbf.v4.new_markdown_cell("## Current and historical impact-memory paths"),
      nbf.v4.new_code_cell('''fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True)
q=primary_iv[(primary_iv.display_configuration=="C1")&(primary_iv.seed==1)]
for p in POLICIES:
    z=q[q.policy==p]
    axs[0].plot(z.interval,z.impact_current_state,label=f"{p} G",color=COLORS[p])
    axs[0].plot(z.interval,z.impact_historical_state,label=f"{p} J",color=COLORS[p],linestyle="--")
    axs[1].plot(z.interval,z.historical_impact_cost,label=p,color=COLORS[p])
axs[0].set_ylabel("State (cents/share)"); axs[0].legend(ncol=3,fontsize=8,frameon=False)
axs[1].axhline(0,color="#444",lw=.7); axs[1].set(xlabel="Interval",ylabel="Historical cost ($)"); axs[1].legend(frameon=False,ncol=3)
fig.suptitle("C1 signed impact states and realized historical cost, seed 1"); fig.tight_layout(); plt.show()
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,metric,title in zip(axs,["current_impact_cost","historical_impact_cost"],["Current impact","Historical impact"]):
    g=primary_iv.groupby(["display_configuration","policy","interval"])[metric].mean().reset_index()
    for p in POLICIES:
        z=g[g.policy==p]; m=z.groupby("display_configuration")[metric].mean()
        ax.plot(m.index,m.values,marker="o",label=p,color=COLORS[p])
    ax.axhline(0,color="#444",lw=.7); ax.set(title=title,ylabel="Mean dollars per interval",xlabel="Configuration")
axs[0].legend(frameon=False); fig.tight_layout(); plt.show()'''),
      nbf.v4.new_markdown_cell("## Interpretation and limitations"),
      nbf.v4.new_markdown_cell("P3 is a nonconvex optimizer and SLSQP results are local, not global, optimality claims. Signed negative historical cost can arise on trades that meet current order needs as well as on opposite-need trades. In C3/C4, only the latter are prohibited; the optimizer still chooses execution timing. C4 signed components are diagnostics and do not sum to its absolute combined-impact penalty. Read the paired cost differences together with inventory paths, gross trading volume, and solver diagnostics.")]
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}),OUT/"P1_P2_P3_Overall_Comparison.ipynb")


if __name__=="__main__":
    # Remove the outdated C1 artifact name from the first, mismatched design.
    (OUT/"P1_P2_P3_Configuration_1_Current_Models.ipynb").unlink(missing_ok=True)
    for configuration in CONFIG_TEXT:
        config_nb(configuration)
    overall_nb()
    print("Created five matched-assumption notebooks:", OUT)
