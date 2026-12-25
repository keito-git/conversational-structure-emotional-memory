"""Review round 2, item 4 and 9.2: recovery experiment with 100 replications.

Reuses the generator and estimator of r1_recovery_sim.py (same conditions and
parameters) and reports, per condition: mean true and estimated excess, bias,
RMSE, 95% dialogue-bootstrap coverage of the true excess, the share of
replications whose interval excludes zero (detection rate), and the fitted
components D, P, kappa (misattribution).
Mode 'trunc': IEMOCAP improvised schedules truncated to the first T turns
(T = 5, 10, 20, 40), so that only dialogue length changes.
Generation parameters: 7 categories; marginal mu = corpus label frequencies
(+0.01 smoothing); speaker states theta ~ Dirichlet(2 mu) when 'het';
copy probabilities rho_self (0.3, or 0.8 for long memory), rho_cont 0.3,
rho_drift 0.4 (mood persists w.p. 0.9 per turn); mechanisms are tried in the
order self, contagion, drift, base; 'event' redraws every theta at a uniform
point in the middle third of the dialogue.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c
from pilot_A_decomp_model_v2 import fit as v2fit
from r1_recovery_sim import COND, arrays, gen, prof

NREP = 100
NBOOT = 200


def one_rep(sched, mu, cfg, seed, fit=True):
    full = gen(sched, mu, cfg, np.random.default_rng(seed), True)
    off = gen(sched, mu, cfg, np.random.default_rng(seed), False)
    allx = np.concatenate([p for p, _ in full]); mt = allx.mean(0); var = ((allx - mt) ** 2).sum(1).mean()
    R, E = arrays(full, mt); Ro, _ = arrays(off, mt)
    d_true = prof(R, var) - prof(Ro, var); d_hat = prof(R, var) - prof(E, var)
    rng = np.random.default_rng(seed + 1); boots = []
    for _ in range(NBOOT):
        ii = rng.integers(0, len(R), len(R)); boots.append(prof(R[ii], var) - prof(E[ii], var))
    lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
    n = R.sum(0)[..., 1]
    ks = int(np.flatnonzero(n[:, 0] > 30)[0]) + 1
    row = dict(true_s=d_true[ks - 1, 0], hat_s=d_hat[ks - 1, 0], lo_s=lo[ks - 1, 0], hi_s=hi[ks - 1, 0],
               true_o1=d_true[0, 1], hat_o1=d_hat[0, 1], lo_o1=lo[0, 1], hi_o1=hi[0, 1])
    if fit:
        f = v2fit(R, E, var); row.update(D=f["D"], P=f["P"], kappa=f["kappa"], tau_p=f["tau_p"])
    return {k: float(v) for k, v in row.items()}


def summarise(rows):
    out = {}
    for key in ("s", "o1"):
        t = np.array([r[f"true_{key}"] for r in rows]); h = np.array([r[f"hat_{key}"] for r in rows])
        lo = np.array([r[f"lo_{key}"] for r in rows]); hi = np.array([r[f"hi_{key}"] for r in rows])
        out[key] = dict(true=t.mean(), hat=h.mean(), bias=(h - t).mean(), rmse=float(np.sqrt(((h - t) ** 2).mean())),
                        sd=h.std(), coverage=((lo <= t) & (t <= hi)).mean(), detect=((lo > 0) | (hi < 0)).mean(),
                        ratio=h.mean() / t.mean() if abs(t.mean()) > 0.006 else None)
    for k in ("D", "P", "kappa", "tau_p"):
        if k in rows[0]:
            out[k] = float(np.mean([r[k] for r in rows]))
    return json.loads(json.dumps(out, default=float))


def run(corpus):
    sched = [s for _, s in c.load_turn(corpus)][:1500]
    lab = np.concatenate([p for p, _ in c.load_turn(corpus)]).argmax(1)
    mu = np.bincount(lab, minlength=7) / len(lab); mu = (mu + 0.01) / (mu + 0.01).sum()
    res = {}
    for cname, cfg in COND.items():
        rows = [one_rep(sched, mu, cfg, 1000 * rep + 7) for rep in range(NREP)]
        res[cname] = summarise(rows)
        s, o = res[cname]["s"], res[cname]["o1"]
        print(f"{corpus} {cname:15s} own true {s['true']:+.3f} hat {s['hat']:+.3f} rmse {s['rmse']:.3f} cov {s['coverage']:.2f} det {s['detect']:.2f} | "
              f"partner true {o['true']:+.3f} hat {o['hat']:+.3f} rmse {o['rmse']:.3f} cov {o['coverage']:.2f} det {o['detect']:.2f} | "
              f"D {res[cname]['D']:.3f} P {res[cname]['P']:.3f} kappa {res[cname]['kappa']:.3f} tau_p {res[cname]['tau_p']:.2f}", flush=True)
        (c.OUT / f"r2_recovery_sim_{corpus}.json").write_text(json.dumps(res, indent=1))


def run_trunc():
    corpus = "iemocap_impro"
    full_sched = [s for _, s in c.load_turn(corpus)]
    lab = np.concatenate([p for p, _ in c.load_turn(corpus)]).argmax(1)
    mu = np.bincount(lab, minlength=7) / len(lab); mu = (mu + 0.01) / (mu + 0.01).sum()
    res = {}
    for T in (5, 10, 20, 40):
        sched = [s[:T] for s in full_sched if len(s) >= T]
        sched = (sched * (1 + 3000 // (T * len(sched))))[: max(len(sched), 3000 // T)]  # similar number of turns per T
        for cname in ("self", "het+longmemory", "het+event", "het"):
            rows = [one_rep(sched, mu, COND[cname], 1000 * rep + 11, fit=False) for rep in range(50)]
            r = summarise(rows); res[f"T{T}|{cname}"] = r
            print(f"trunc T={T:3d} n_dial={len(sched)} {cname:15s} own true {r['s']['true']:+.3f} hat {r['s']['hat']:+.3f} ratio {r['s']['ratio']}", flush=True)
            (c.OUT / "r2_recovery_trunc_iemocap.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "trunc":
        run_trunc()
    else:
        run(sys.argv[1])
