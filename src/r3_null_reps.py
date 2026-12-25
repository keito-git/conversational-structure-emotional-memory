"""Review round 3, comment 10: false-alarm and coverage rates of the estimator under
heterogeneity alone, with 500 replications (same generator as r2_recovery_sim.py)."""
import json, sys
import numpy as np
import r1_common as c
from r1_recovery_sim import COND
from r2_recovery_sim import one_rep, summarise
corpus = sys.argv[1]
sched = [s for _, s in c.load_turn(corpus)][:1500]
lab = np.concatenate([p for p, _ in c.load_turn(corpus)]).argmax(1)
mu = np.bincount(lab, minlength=7) / len(lab); mu = (mu + 0.01) / (mu + 0.01).sum()
rows = [one_rep(sched, mu, COND["het"], 1000 * rep + 7, fit=False) for rep in range(500)]
r = summarise(rows)
for k in ("s", "o1"):
    for m in ("coverage", "detect"):
        p = r[k][m]; r[k][m + "_mc_se"] = float(np.sqrt(p * (1 - p) / 500))
print(corpus, json.dumps(r), flush=True)
(c.OUT / f"r3_null_reps_{corpus}.json").write_text(json.dumps(r, indent=1))
