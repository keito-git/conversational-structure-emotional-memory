"""Review round 4 (manuscript 6): calibrated tests and direct comparison of three models.

Models for one speaker's sequence of n labels (seven categories, mu = IEMOCAP improvised):
  A  stable state : theta ~ Dirichlet(alpha mu); labels iid from theta
  B  carry-over   : y_1 ~ mu; y_t = y_{t-1} w.p. rho, else ~ mu;  rho = 1/(alpha+1)
  Cm state change, known midpoint: theta_1, theta_2 iid Dirichlet(alpha mu) (same alpha as A);
     theta_1 for the first floor(n/2) labels, theta_2 for the rest (the later part is longer for odd n)
  Cu state change, unknown change point: as Cm, with the change point tau uniform on 1..n-1
Likelihoods are of the ordered sequence. For A, P(y_1:n) = G(a)/G(a+n) prod_i G(a mu_i + n_i)/G(a mu_i)
(Dirichlet integrated, no multinomial coefficient). Cu averages over tau.
Tests: log-likelihood ratio, rounded to 1e-9 so that exact ties (as for n = 2 between A and B,
Proposition 5) are ties; threshold from 5,000 samples of the null model; ties at the threshold are
rejected at random with the probability that gives a 5% rejection rate on the calibration samples.
False alarms are measured on 2,000 independent null samples, power on 2,000 samples of each other
model. Three-way classification picks the model with the largest likelihood (equal priors).
"""
from __future__ import annotations

import json

import numpy as np
from scipy.special import gammaln, logsumexp

import r1_common as c
from r2_absorption_identifiability import MU, K, gen_A, gen_B

RNG = np.random.default_rng(20261228)
SCAL, SEVAL = 5000, 2000


def llA(Y, a):
    if Y.shape[1] == 0:
        return np.zeros(len(Y))
    cnt = np.stack([(Y == k).sum(1) for k in range(K)], 1); n = Y.shape[1]
    return gammaln(a) - gammaln(a + n) + (gammaln(a * MU + cnt) - gammaln(a * MU)).sum(1)


def llB(Y, r):
    same = Y[:, 1:] == Y[:, :-1]
    return np.log(MU[Y[:, 0]]) + np.log(r * same + (1 - r) * MU[Y[:, 1:]]).sum(1)


def llCm(Y, a):
    h = Y.shape[1] // 2
    return llA(Y[:, :h], a) + llA(Y[:, h:], a)


def llCu(Y, a):
    n = Y.shape[1]
    if n < 2:
        return llA(Y, a)
    L = np.stack([llA(Y[:, :t], a) + llA(Y[:, t:], a) for t in range(1, n)], 1)
    return logsumexp(L, 1) - np.log(n - 1)


def gen_C(M, n, a, rng, known=True):
    th1 = rng.dirichlet(a * MU, M); th2 = rng.dirichlet(a * MU, M)
    tau = np.full(M, n // 2) if known else rng.integers(1, n, M) if n > 1 else np.zeros(M, int)
    th = np.where((np.arange(n)[None, :] < tau[:, None])[:, :, None], th1[:, None, :], th2[:, None, :])
    u = rng.random((M, n, 1))
    return (u > th.cumsum(2)).sum(2).clip(0, K - 1)


def gen(model, S, N, n, a, rho):
    M = S * N
    if model == "A":
        Y = gen_A(M, n, a, RNG)
    elif model == "B":
        Y = gen_B(M, n, rho, RNG)
    else:
        Y = gen_C(M, n, a, RNG, known=(model == "Cm"))
    return Y


def loglik(model, Y, a, rho, S, N):
    f = {"A": lambda: llA(Y, a), "B": lambda: llB(Y, rho), "Cm": lambda: llCm(Y, a), "Cu": lambda: llCu(Y, a)}[model]
    return f().reshape(S, N).sum(1)


def calibrated_rate(null_cal, alt):
    """Randomized 5% test: reject if s > thr, and with probability g if s == thr."""
    s0 = np.round(null_cal, 9); thr = np.quantile(s0, 0.95)
    p_gt, p_eq = (s0 > thr).mean(), (s0 == thr).mean()
    g = 0.0 if p_eq == 0 else max(0.0, (0.05 - p_gt) / p_eq)
    v = np.round(alt, 9)
    r = (v > thr).mean() + g * (v == thr).mean()
    return float(r), float(1.96 * np.sqrt(max(r * (1 - r), 1e-9) / len(v)))


def cell(N, n, rho):
    a = 1 / rho - 1; models = ["A", "B", "Cm", "Cu"]
    cal = {m: gen(m, SCAL, N, n, a, rho) for m in models}
    ev = {m: gen(m, SEVAL, N, n, a, rho) for m in models}
    LLc = {g: {m: loglik(m, cal[g], a, rho, SCAL, N) for m in models} for g in models}
    LLe = {g: {m: loglik(m, ev[g], a, rho, SEVAL, N) for m in models} for g in models}
    out = {}
    # test of null H0 against alternative H1: statistic llH1 - llH0
    tests = [("A", "B"), ("A", "Cm"), ("A", "Cu"), ("Cm", "B"), ("Cu", "B"), ("B", "Cm"), ("B", "Cu")]
    for h0, h1 in tests:
        stat_c = LLc[h0][h1] - LLc[h0][h0]
        for g in models:
            r = calibrated_rate(stat_c, LLe[g][h1] - LLe[g][h0])
            out[f"test_{h0}_vs_{h1}|gen_{g}"] = r
    # three-way classification (A, B, Cm) and (A, B, Cu)
    for cm in ("Cm", "Cu"):
        trio = ["A", "B", cm]
        conf = {}
        for g in trio:
            L = np.stack([LLe[g][m] for m in trio], 1)
            pick = L.argmax(1)
            conf[g] = [float((pick == j).mean()) for j in range(3)]
        out[f"three_way_{cm}"] = conf
        out[f"three_way_{cm}_accuracy"] = float(np.mean([conf[g][j] for j, g in enumerate(trio)]))
    return out


if __name__ == "__main__":
    import sys
    extra = len(sys.argv) > 1 and sys.argv[1] == "extra"
    res = {}
    plan = [("one_dialogue", 0.3, 2, n) for n in (2, 3, 5, 10, 20, 50, 100)] + \
           [("one_dialogue", 0.6, 2, n) for n in (2, 3, 5, 10, 20, 50, 100)] + \
           [(f"B{B}", 0.1, None, n) for B in (500, 2000) for n in (2, 3, 4, 5, 10, 20, 40, 100)]
    if extra:
        plan = [(f"B{B}", rho, None, n) for rho, Bs in ((0.1, (200, 1000)), (0.3, (200, 500, 1000, 2000))) for B in Bs for n in (2, 3, 4, 5, 10, 20, 40, 100)]
    for design, rho, N, n in plan:
        if N is None:
            N = int(design[1:]) // n
        r = cell(N, n, rho); key = f"rho{rho}|{design}|n{n}"; res[key] = r
        ab = r["test_A_vs_B|gen_B"][0]; fa = r["test_A_vs_B|gen_A"][0]; mis = r["test_A_vs_B|gen_Cu"][0]
        cb = r["test_Cu_vs_B|gen_B"][0]; cbfa = r["test_Cu_vs_B|gen_Cu"][0]
        print(f"{key}: A-vs-B power {ab:.3f} FA {fa:.3f} misread(Cu) {mis:.3f} | Cu-vs-B power {cb:.3f} FA {cbfa:.3f} | 3way(Cu) acc {r['three_way_Cu_accuracy']:.3f}", flush=True)
        (c.OUT / ("r4_three_models_extra.json" if extra else "r4_three_models.json")).write_text(json.dumps(res, indent=1))
