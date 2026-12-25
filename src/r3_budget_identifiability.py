"""Review round 3, Major comments 7 and 11: identifiability under a fixed observation
budget, with independent calibration and Monte Carlo uncertainty.

Models (seven categories, mu = IEMOCAP improvised marginal):
  A stable state : theta ~ Dirichlet(alpha mu), labels iid from theta
  B carry-over   : y_1 ~ mu; y_t = y_{t-1} w.p. rho, else ~ mu;  rho = 1/(alpha+1)
  C state change : theta_1, theta_2 ~ Dirichlet(alpha mu) iid; theta_1 for the first
                   half of the speaker's turns, theta_2 for the second half; no copying
Designs: a budget of B in {200, 500, 1000, 2000} turns split into N = floor(B/n) speaker
sequences of n turns (n in 2..100), and one dialogue of two speakers (N = 2).
Decision rules: likelihood ratio with known parameters (model A likelihood integrates
theta analytically: Dirichlet-multinomial), fitted likelihoods (each model one
parameter, alpha on a log grid 0.05..200 with 60 points, rho on 0..0.98 with 50 points),
W1 excess of adjacent own turns. Thresholds = 95th percentile of the statistic over
S = 400 calibration samples from A; false alarms are measured on another 400 samples from
A, power on 400 samples from B, and misreading on 400 samples from C. Estimation: rho_hat
by maximum likelihood under B, and the W1 excess divided by rho (recovered share).
"""
from __future__ import annotations

import json

import numpy as np

import r1_common as c
from r2_absorption_identifiability import MU, K, gen_A, gen_B, loglik_A, loglik_B, w1_excess

RNG = np.random.default_rng(20261227)
S = 400
AG = np.exp(np.linspace(np.log(0.05), np.log(200), 60)); RG = np.linspace(0.0, 0.98, 50); RG_FINE = np.linspace(0, 0.98, 99)


def gen_C(N, n, a, rng):
    h = n // 2
    Y1 = gen_A(N, max(h, 1), a, rng) if h > 0 else np.zeros((N, 0), int)
    Y2 = gen_A(N, n - h, a, rng)
    return np.concatenate([Y1, Y2], 1)[:, :n]


def stat(y, a, rho):
    return dict(oracle=float((loglik_B(y, [rho])[0] - loglik_A(y, [a])[0]).sum()),
                fitted=float(loglik_B(y, RG).sum(1).max() - loglik_A(y, AG).sum(1).max()),
                w1=float(w1_excess(y)))


def cell(N, n, rho):
    a = 1 / rho - 1
    samp = {m: [stat(g(N, n, p, RNG), a, rho) for _ in range(S)] for m, g, p in
            (("Acal", gen_A, a), ("Aeval", gen_A, a), ("C", gen_C, a))}
    Bs = [gen_B(N, n, rho, RNG) for _ in range(S)]
    samp["B"] = [stat(y, a, rho) for y in Bs]
    out = {}
    for k in ("oracle", "fitted", "w1"):
        thr = np.quantile([s[k] for s in samp["Acal"]], 0.95)
        for m, lab in (("Aeval", "false_alarm"), ("B", "power"), ("C", "misread")):
            v = np.array([s[k] for s in samp[m]]); p = float((v > thr).mean())
            out[f"{k}|{lab}"] = [p, float(1.96 * np.sqrt(max(p * (1 - p), 1e-9) / S))]
    rh = np.array([RG_FINE[loglik_B(y, RG_FINE).sum(1).argmax()] for y in Bs])
    out["rho_hat_rmse"] = float(np.sqrt(((rh - rho) ** 2).mean())); out["rho_hat_bias"] = float((rh - rho).mean())
    out["w1_recovered"] = float(np.mean([s["w1"] for s in samp["B"]]) / rho)
    return out


if __name__ == "__main__":
    res = {}
    for rho in (0.1, 0.3):
        for budget in (200, 500, 1000, 2000):
            for n in (2, 3, 4, 5, 10, 20, 40, 100):
                N = budget // n
                if N < 2:
                    continue
                r = cell(N, n, rho); res[f"rho{rho}|B{budget}|n{n}"] = r
                print(f"rho={rho} B={budget} n={n} N={N}: " + "  ".join(f"{k} {v[0]:.2f}" if isinstance(v, list) else f"{k} {v:.3f}" for k, v in r.items()), flush=True)
                (c.OUT / "r3_budget_identifiability.json").write_text(json.dumps(res, indent=1))
    for rho in (0.3, 0.6):
        for n in (2, 3, 5, 10, 20, 50, 100):
            r = cell(2, n, rho); res[f"rho{rho}|one_dialogue|n{n}"] = r
            print(f"one dialogue rho={rho} n={n}: " + "  ".join(f"{k} {v[0]:.2f}" if isinstance(v, list) else f"{k} {v:.3f}" for k, v in r.items()), flush=True)
            (c.OUT / "r3_budget_identifiability.json").write_text(json.dumps(res, indent=1))
