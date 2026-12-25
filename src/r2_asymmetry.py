"""Review round 2, Major comment 4: symmetric and antisymmetric parts of the
transition matrix.

Turn level (first utterance of each turn), lag 1. M[i, j] = mean of p_t[i] p_{t+1}[j]
over adjacent turns. Deviation from independence: Dv = M - m_a m_b^T, where m_a and
m_b are the marginals of the source and target positions. Antisymmetric part
A = (M - M^T)/2 (direction of time); symmetric part S = (Dv + Dv^T)/2.
Asymmetry share a = ||A||_F / ||Dv||_F.
Under N1 (turns permuted within the dialogue) the expected M is exactly symmetric,
so a > 0 under N1 is finite-sample noise; we compare the real a with 200 N1 and W1
draws, test each pair (i<j) for direction with the N1 draws (two-sided, Benjamini-
Hochberg at 0.05), and repeat after dropping the first two and the last two turns of
every dialogue (opening and closing effects).
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c

K = 7
NW = 200
SEED = 20261226
EMO = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]


def mat(D):
    A = np.concatenate([p[:-1] for p, _ in D if len(p) > 1]); B = np.concatenate([p[1:] for p, _ in D if len(p) > 1])
    M = A.T @ B / len(A)
    Dv = M - np.outer(A.mean(0), B.mean(0))
    return M, Dv


def share(M, Dv):
    As = (M - M.T) / 2
    return float(np.linalg.norm(As) / np.linalg.norm(Dv))


def perm(D, kind, rng):
    out = []
    for p, s in D:
        if kind == "N1":
            out.append((p[rng.permutation(len(p))], s)); continue
        q = p.copy()
        for sp in np.unique(s):
            idx = np.flatnonzero(s == sp); q[idx] = p[idx[rng.permutation(len(idx))]]
        out.append((q, s))
    return out


def bh(p, q=0.05):
    o = np.argsort(p); m = len(p); thr = q * np.arange(1, m + 1) / m
    ok = p[o] <= thr; k = np.flatnonzero(ok).max() + 1 if ok.any() else 0
    sig = np.zeros(m, bool); sig[o[:k]] = True
    return sig


def analyse(D, rng):
    M, Dv = mat(D); a = share(M, Dv); As = (M - M.T) / 2
    nul = {"N1": [], "W1": []}; asN1 = []; MW1 = []
    for _ in range(NW):
        for kind in ("N1", "W1"):
            Mn, Dn = mat(perm(D, kind, rng)); nul[kind].append(share(Mn, Dn))
            if kind == "N1":
                asN1.append((Mn - Mn.T) / 2)
            else:
                MW1.append(Mn)
    asN1 = np.array(asN1); MW1 = np.mean(MW1, 0)
    iu = np.triu_indices(K, 1)
    pv = np.array([(np.sum(np.abs(asN1[:, i, j]) >= abs(As[i, j])) + 1) / (NW + 1) for i, j in zip(*iu)])
    sig = bh(pv)
    _, DvW = mat(D); dif = M - MW1
    res = dict(a_real=a, a_N1_mean=float(np.mean(nul["N1"])), a_N1_q95=float(np.quantile(nul["N1"], 0.95)),
               p_vs_N1=float((np.sum(np.array(nul["N1"]) >= a) + 1) / (NW + 1)),
               a_W1_mean=float(np.mean(nul["W1"])),
               asym_norm_real=float(np.linalg.norm(As)), asym_norm_W1=float(np.linalg.norm((MW1 - MW1.T) / 2)),
               asym_share_of_real_minus_W1=float(np.linalg.norm((dif - dif.T) / 2) / np.linalg.norm(dif)),
               n_sig_pairs=int(sig.sum()),
               sig_pairs=[dict(pair=f"{EMO[i] if j != i else ''}->{EMO[j]}" if As[i, j] > 0 else f"{EMO[j]}->{EMO[i]}",
                               diff=float(2 * abs(As[i, j])), p=float(p)) for (i, j), p, s in zip(zip(*iu), pv, sig) if s])
    return res


def run(name):
    D = c.load_turn(name)
    rng = np.random.default_rng(SEED)
    res = {"all": analyse(D, rng)}
    Dt = [(p[2:-2], s[2:-2]) for p, s in D if len(p) >= 6]
    res["trimmed"] = analyse(Dt, rng)
    for k, r in res.items():
        print(f"{name:26s} {k:8s} a_real {r['a_real']:.3f}  N1 mean {r['a_N1_mean']:.3f} q95 {r['a_N1_q95']:.3f} p {r['p_vs_N1']:.3f} | W1 {r['a_W1_mean']:.3f} | "
              f"asym(real-W1) {r['asym_share_of_real_minus_W1']:.3f} | sig pairs {r['n_sig_pairs']} {[(x['pair'], round(x['diff'], 4)) for x in r['sig_pairs']]}", flush=True)
    (c.OUT / f"r2_asymmetry_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
