"""Write a result-focused summary of the matched-assumption experiments."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"results/tables/alternative_configs"
daily=pd.read_csv(DATA/"daily_metrics.csv")
paired=pd.read_csv(DATA/"paired_differences.csv")
speculation=pd.read_csv(DATA/"speculation_impact_attribution.csv")
source_path=DATA/"p2_source_reference_daily.csv"
source=pd.read_csv(source_path) if source_path.exists() else pd.DataFrame()
OUT=ROOT/"docs/alternative_configs/executive_summary.md"

def mean(cfg,pol,col):
    return float(daily[(daily.configuration==cfg)&(daily.policy==pol)][col].mean())

def pair(cfg,metric="total_execution_cost_dollars"):
    label={"C1":"C1_P3_schedule_vs_P2_equal_split"}.get(cfg,f"{cfg}_P3_vs_P2_equal_split")
    return paired[(paired.comparison==label)&(paired.metric==metric)].iloc[0]

def money(x):
    return f"${x:,.2f}"

lines=[
"# Executive summary: matched-assumption P1/P2/P3 comparison", "",
"## Experimental design", "",
"The study uses the same generated orders and trader attributes for 100 days (seeds 1–100), with 78 five-minute intervals, zero initial inventory, common deadlines, a $100 reference price, a $0.30/share fee, alpha 0.02, and the existing five-lag signed impact memory. P1 is unchanged. Source P2/P3 implementations are preserved; the experimental P2 variant is separately identified in `models.py`.", "",
"The source P2 executes each interval's net requirement immediately and ends at zero inventory, so it cannot share signed inventory permissions with an inventory-carry optimizer. The matched comparison uses a fixed, deterministic P2 heuristic: internally match same-interval orders, then split the current known signed net need evenly over remaining intervals and close flat. P3 optimizes the external execution timing. C1's primary P3 comparison uses schedule fills, matching P2; the exact arrival-fill source P3 is retained separately.", "",
"The supplied Baseline Model PDF describes fees-only P1 pseudocode, while repository P1 also charges current and historical impact. P1 is preserved unchanged, so results reproduce the code. Full assumptions and the distinction between source P2 and the P2 heuristic are documented in `model_audit.md`.", "",
"## Mean cost and inventory by matched configuration", "",
"| Configuration | Policy | Mean total cost/day | Mean fees | Mean current impact | Mean historical impact | Mean |I| | Mean peak |I| | Gross external shares/day |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"
]
for cfg in ["C1","C2","C3","C4"]:
    policy_cfg={"P1":"C1"}.get("P1")
    for pol in ["P1","P2","P3"]:
        data_cfg="C1_schedule" if cfg=="C1" and pol=="P3" else cfg
        row=daily[(daily.configuration==data_cfg)&(daily.policy==pol)].mean(numeric_only=True)
        label="P3 (schedule-fill primary)" if cfg=="C1" and pol=="P3" else pol
        lines.append("| {} | {} | {} | {} | {} | {} | {:,.0f} | {:,.0f} | {:,.0f} |".format(
            cfg,label,money(row.total_execution_cost_dollars),money(row.fee_dollars),
            money(row.current_impact_cost_dollars),money(row.historical_impact_cost_dollars),
            row.mean_absolute_inventory,row.peak_absolute_inventory,row.external_gross_volume))
lines += ["", "## P3 optimizer versus P2 heuristic", "",
"Each paired estimate is P3 minus P2 on the same day and order-flow scenario. Negative cost differences favor P3. For C1, P3 means the schedule-fill companion.", "",
"| Configuration | Paired cost difference (P3−P2) | 95% paired CI | P3 mean |I| change | P3 gross-volume change |", "|---|---:|---:|---:|---:|"]
for cfg in ["C1","C2","C3","C4"]:
    r=pair(cfg)
    dcfg="C1_schedule" if cfg=="C1" else cfg
    inv=mean(dcfg,"P3","mean_absolute_inventory")-mean(cfg,"P2","mean_absolute_inventory")
    vol=mean(dcfg,"P3","external_gross_volume")-mean(cfg,"P2","external_gross_volume")
    lines.append(f"| {cfg} | {money(r.mean_difference)} | [{money(r.ci95_low)}, {money(r.ci95_high)}] | {inv:,.0f} shares | {vol:,.0f} shares/day |")
lines += ["", "### Cost components", ""]
for cfg in ["C1","C2","C3","C4"]:
    rfee=pair(cfg,"fee_dollars"); rcur=pair(cfg,"current_impact_cost_dollars"); rhist=pair(cfg,"historical_impact_cost_dollars")
    lines.append(f"- **{cfg}:** P3 minus P2 is {money(rfee.mean_difference)} in fees, {money(rcur.mean_difference)} in current impact, and {money(rhist.mean_difference)} in signed historical impact.")
lines += ["", "## What each constraint changes", "",
f"- **C2 nonnegative inventory:** both P2 and P3 enforce `I_t >= 0` after every interval's external trade and close flat. P2's mean cost changes by {money(mean('C2','P2','total_execution_cost_dollars')-mean('C1','P2','total_execution_cost_dollars'))}/day versus C1; P3's cost changes by {money(mean('C2','P3','total_execution_cost_dollars')-mean('C1_schedule','P3','total_execution_cost_dollars'))}/day versus the matched C1 P3. The P3 cost change is paired in `paired_differences.csv`.",
"- **C3 no-speculation:** both policies allow signed inventory. P2's no-opposite-need condition is redundant because `x_t=X_t/N_t` by construction; the implementation verifies that C1 and C3 P2 paths match. P3 retains optimized timing while each planned external trade follows the sign of its current known net need.",
"- **C4 absolute impact:** both policies use `fee + |x_t(G_t+J_t)|/100`; current and historical states remain signed. P3 uses the objective to select trades. P2 is a fixed heuristic, so its C4 path matches C3 and only its reported cost changes.",
"- **P1:** unchanged in all four configurations and shown as a fixed direct-routing reference.",
"", "## Source P2 reference and negative historical impact", ""]
if not source.empty:
    lines.append(f"The untouched source P2 immediate-netting reference averages {money(source.total_execution_cost_dollars.mean())}/day, with mean absolute inventory {source.mean_absolute_inventory.mean():,.0f} and gross external volume {source.external_gross_volume.mean():,.0f} shares/day. It is reported separately because its zero-carry execution mechanism cannot satisfy the common signed-inventory assumptions of C1/C3/C4.")
else:
    lines.append("The original immediate-netting P2 implementation is preserved as source code and its previous daily output is saved separately when available. It is not mixed into C1–C4 because it forces inventory to zero each interval.")
if not speculation.empty:
    s=speculation.loc[speculation.configuration.eq("C1_schedule")]
    if not s.empty:
        r=s.iloc[0]
        lines.append(f"For schedule-fill C1 P3, opposite-need trades average {r.opposite_need_volume:,.0f} shares/day and contribute {money(r.opposite_historical_negative_gross)}/day in gross negative historical cost ({r.opposite_share_of_gross_negative_historical_pct:.1f}% of all gross negative historical contributions). This is descriptive accounting, not a causal proof that the optimizer selected trades primarily to reduce historical cost. Need-aligned trades can also have negative historical cost through timing.")
lines += ["", "## Limits and artifacts", "",
"P3's nonlinear objective is solved locally; the notebook reports feasibility and solver diagnostics without claiming global optimality. The no-speculation sign rule is an explicit modeling choice, not a conclusion that all counter-direction trading is improper. C4 total cost uses an absolute impact penalty, so its signed current/historical columns are diagnostics and should not be summed to reconstruct the objective.",
"", "The five notebooks in `notebooks/configurations/` include daily cost distributions, inventory paths and exposure, external buy/sell/net/gross volume, and signed current/historical impact-memory states and costs. `paired_differences.csv` contains seed-paired P3-minus-P2 estimates and 95% confidence intervals. `p2_source_reference_daily.csv` preserves the original source P2 baseline separately.", ""]
OUT.write_text("\n".join(lines),encoding="utf-8")
print(OUT)
