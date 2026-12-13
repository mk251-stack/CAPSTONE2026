"""Check that rescaling the weights (impact weight = 1) does not remove the S2-S4 gap (10 days)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from experiments.alternative_configs import models
from src.strategies.p1_baseline import generate_schedule
ref = json.load(open("results/tables/weighted_p3/reference_values.json"))
def job(a):
    name, lam, seed = a
    fw = (lam / ref["fee_range"]) / ((1 - lam) / ref["impact_range"])   # impact weight = 1
    _, sc = generate_schedule(seed, 0.5)
    b, _ = models.run_p3_variant(sc, no_speculation=True, absolute_impact=True, fee_weight=fw, impact_weight=1.0)
    return dict(scenario=name, seed=seed, total_cost=sum(r["fee_dollars"] + r["absolute_total_impact_penalty_dollars"] for r in b),
                not_converged=sum(r["solver_status"] == "feasible_local_candidate" for r in b) / len(b))
jobs = [(n, l, s) for n, l in [("S2_impact_prioritized", .25), ("S3_balanced", .5), ("S4_fee_prioritized", .75)] for s in range(1, 11)]
with ProcessPoolExecutor(2) as ex:
    r = pd.DataFrame(list(ex.map(job, jobs)))
r.to_csv("results/tables/weighted_p3/rescaled_check.csv", index=False)
d = pd.read_csv("results/tables/weighted_p3/daily_results.csv")
d = d[d.seed <= 10]
s1 = d[d.scenario == "S1_impact_focused"].set_index("seed").total_cost
for n, g in r.groupby("scenario"):
    orig = d[d.scenario == n].set_index("seed").total_cost
    g = g.set_index("seed")
    print(n, "rescaled - S1:", round((g.total_cost - s1).mean(), 2), "| original weights - S1:", round((orig - s1).mean(), 2),
          "| not converged:", round(g.not_converged.mean(), 3))
