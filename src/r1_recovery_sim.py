"""Review R1 item 3: recovery experiment with known generating processes.

Speaker schedules and dialogue lengths are taken from a real corpus (turn level).
Labels (7 categories, one-hot) are generated per turn t of speaker s:
  with prob rho_self  : copy s's own last label (self carry-over; long memory if large)
  else w.p. rho_cont  : copy the label of turn t-1 when it was another speaker (contagion)
  else w.p. rho_drift : copy the dialogue mood m_t (m_t persists w.p. 0.9 per turn,
                        else is redrawn from the corpus marginal) (shared slow drift)
  else                : draw from the speaker state theta_{d,s}
theta_{d,s} ~ Dirichlet(a * mu) (heterogeneity; a = inf means theta = mu).
Event condition: every theta is redrawn at a random point in the middle of the dialogue.
Truth: the excess over the same process with all temporal parts switched off and the
same theta draws (common random numbers): d_true(k) = r_full(k) - r_off(k).
Estimator: d_hat(k) = r(k) - E_W1[r(k)] (exact W1 expectation), plus the paper's
parametric fit (D, P, kappa). Metrics per condition over replicates: true and estimated
excess at the first same-speaker lag and at partner lag 1, bias, 95% bootstrap coverage,
the fitted components, the ratio of the estimated to the true excess summed over lags 1..3 (the
nearest lags), and the same for short (<10 turns) and long (>=10 turns) dialogues.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c
from pilot_A_decomp_model_v2 import fit as v2fit
from r1_excess_and_short import expected_matrix

KMAX = 16
NREP = 10
NBOOT = 100
K = 7
COND = {
    "het":            dict(a=2.0),
    "self":           dict(a=np.inf, rho_self=0.3),
    "contagion":      dict(a=np.inf, rho_cont=0.3),
    "drift":          dict(a=np.inf, rho_drift=0.4),
    "het+self":       dict(a=2.0, rho_self=0.3),
    "het+contagion":  dict(a=2.0, rho_cont=0.3),
    "self+drift":     dict(a=np.inf, rho_self=0.3, rho_drift=0.4),
    "all":            dict(a=2.0, rho_self=0.3, rho_cont=0.2, rho_drift=0.3),
    "het+longmemory": dict(a=2.0, rho_self=0.8),
    "het+event":      dict(a=2.0, event=True),
}


def gen(sched, mu, cfg, rng, temporal=True):
    a = cfg.get("a", np.inf)
    rs, rc, rd = (cfg.get("rho_self", 0), cfg.get("rho_cont", 0), cfg.get("rho_drift", 0)) if temporal else (0, 0, 0)
    out = []
    for s in sched:
        r2 = np.random.default_rng(rng.integers(2**63))  # common random numbers for theta
        _, inv = np.unique(s, return_inverse=True); ns = inv.max() + 1; T = len(s)
        th = np.tile(mu, (ns, 1)) if np.isinf(a) else r2.dirichlet(a * mu, ns)
        th2 = np.tile(mu, (ns, 1)) if np.isinf(a) else r2.dirichlet(a * mu, ns)
        cp = r2.integers(T // 3, max(T // 3 + 1, 2 * T // 3)) if cfg.get("event") else T + 1
        u = rng.random((T, 4)); base = [r2.choice(K, p=(th2 if t >= cp else th)[inv[t]]) for t in range(T)]
        y = np.zeros(T, int); last = {}; m = rng.choice(K, p=mu)
        for t in range(T):
            if t > 0 and rng.random() > 0.9:
                m = rng.choice(K, p=mu)
            if inv[t] in last and u[t, 0] < rs:
                y[t] = last[inv[t]]
            elif t > 0 and inv[t - 1] != inv[t] and u[t, 1] < rc:
                y[t] = y[t - 1]
            elif u[t, 2] < rd:
                y[t] = m
            else:
                y[t] = base[t]
            last[inv[t]] = y[t]
        out.append((np.eye(K)[y], s))
    return out


def arrays(dialogs, mt):
    """real and W1-expected arrays in pilot_A_decomp_model_v2 format [n, KMAX, 2, 2]."""
    R = np.zeros((len(dialogs), KMAX, 2, 2)); E = np.zeros_like(R)
    for i, (p, s) in enumerate(dialogs):
        z = p - mt; _, inv = np.unique(s, return_inverse=True)
        Em, _ = expected_matrix(z, inv, inv.max() + 1)
        for k in range(1, min(KMAX, len(p) - 1) + 1):
            pr = (z[:-k] * z[k:]).sum(1); e = Em[inv[:-k], inv[k:]]; same = inv[:-k] == inv[k:]
            for j, msk in enumerate((same, ~same)):
                R[i, k - 1, j] = pr[msk].sum(), msk.sum(); E[i, k - 1, j] = e[msk].sum(), msk.sum()
    return R, E


def prof(A, var):
    t = A.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return t[..., 0] / t[..., 1] / var


def run(corpus):
    sched = [s for _, s in c.load_turn(corpus)]
    if len(sched) > 1500:
        sched = sched[:1500]
    lab = np.concatenate([p for p, _ in c.load_turn(corpus)]).argmax(1)
    mu = np.bincount(lab, minlength=K) / len(lab); mu = (mu + 0.01) / (mu + 0.01).sum()
    lens = np.array([len(s) for s in sched]); short = lens < 10
    res = {}
    for cname, cfg in COND.items():
        rows = []
        for rep in range(NREP):
            seed = 1000 * rep + 7
            full = gen(sched, mu, cfg, np.random.default_rng(seed), True)
            off = gen(sched, mu, cfg, np.random.default_rng(seed), False)
            allx = np.concatenate([p for p, _ in full]); mt = allx.mean(0); var = ((allx - mt) ** 2).sum(1).mean()
            R, E = arrays(full, mt); Ro, _ = arrays(off, mt)
            d_true = prof(R, var) - prof(Ro, var); d_hat = prof(R, var) - prof(E, var)
            boots = []
            rng = np.random.default_rng(seed + 1)
            for _ in range(NBOOT):
                ii = rng.integers(0, len(R), len(R)); boots.append(prof(R[ii], var) - prof(E[ii], var))
            lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
            n = R.sum(0)[..., 1]; okm = n > 30
            ks = int(np.flatnonzero(okm[:, 0])[0]) + 1
            fitp = v2fit(R, E, var)
            near = np.zeros_like(okm); near[:3] = True; near &= okm
            sub = {}
            for nm, msk in (("short", short), ("long", ~short)):
                if msk.sum() > 20:
                    den = np.nansum((prof(R[msk], var) - prof(Ro[msk], var))[near])
                    sub[nm] = float(np.nansum((prof(R[msk], var) - prof(E[msk], var))[near]) / den) if abs(den) > 1e-3 else np.nan
            tot_true = np.nansum(d_true[near]); tot_hat = np.nansum(d_hat[near])
            rows.append(dict(ks=ks, true_s=d_true[ks - 1, 0], hat_s=d_hat[ks - 1, 0], cov_s=lo[ks - 1, 0] <= d_true[ks - 1, 0] <= hi[ks - 1, 0],
                             true_o1=d_true[0, 1], hat_o1=d_hat[0, 1], cov_o1=lo[0, 1] <= d_true[0, 1] <= hi[0, 1],
                             recovered=tot_hat / tot_true if abs(tot_true) > 1e-3 else np.nan,
                             D=fitp["D"], P=fitp["P"], kappa=fitp["kappa"], tau_p=fitp["tau_p"], tau_d=fitp["tau_d"],
                             rec_short=sub.get("short", np.nan), rec_long=sub.get("long", np.nan)))
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        agg["sd_hat_s"] = float(np.std([r["hat_s"] for r in rows])); agg["sd_hat_o1"] = float(np.std([r["hat_o1"] for r in rows]))
        res[cname] = agg
        print(f"{corpus} {cname:15s} d_s true {agg['true_s']:+.3f} hat {agg['hat_s']:+.3f} cov {agg['cov_s']:.2f} | d_o1 true {agg['true_o1']:+.3f} hat {agg['hat_o1']:+.3f} cov {agg['cov_o1']:.2f} | "
              f"recovered {agg['recovered']:.2f} (short {agg['rec_short']:.2f} long {agg['rec_long']:.2f}) | D {agg['D']:.3f} P {agg['P']:.3f} kappa {agg['kappa']:.3f} tau_p {agg['tau_p']:.2f}", flush=True)
    (c.OUT / f"r1_recovery_sim_{corpus}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
