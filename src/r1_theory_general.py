"""Review R1 item 1: general form of Proposition 1.

Under a memoryless model with dialogue-specific speaker states, the expected
lag-k covariance depends on WHICH speakers occupy positions t and t+k:
  C(k) = sum_d w_d sum_{i,j} P_d(S_t=i, S_{t+k}=j) <eta_{d,i}, eta_{d,j}>.
The linear form in P_same(k) is the special case in which the mean same-speaker
and cross-speaker inner products do not depend on k.
Plug-in version: within each dialogue, eta_i is estimated from speaker i's turns.
For same-speaker pairs we use the leave-pair-out inner product
(|S_i|^2 - Q_i) / (n_i (n_i - 1)), which is exactly the expectation under W1
(within-speaker permutation of turn labels). We compare, for lags 1..16:
  real r(k); general plug-in G(k); linear fit a + b P_same(k) to r(k) and to G(k).
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c

KMAX = 16


def profiles(dialogs):
    allx = np.concatenate([p for p, _ in dialogs]); mt = allx.mean(0)
    var = ((allx - mt) ** 2).sum(1).mean()
    num_r = np.zeros(KMAX); num_g = np.zeros(KMAX); n = np.zeros(KMAX); ns = np.zeros(KMAX)
    num_g_lin = np.zeros(KMAX)
    for p, s in dialogs:
        z = p - mt
        spk, inv = np.unique(s, return_inverse=True)
        S = np.stack([z[inv == i].sum(0) for i in range(len(spk))])
        Q = np.array([(z[inv == i] ** 2).sum() for i in range(len(spk))])
        cnt = np.bincount(inv, minlength=len(spk)).astype(float)
        mean = S / cnt[:, None]
        same_ip = np.where(cnt > 1, ((S ** 2).sum(1) - Q) / np.maximum(cnt * (cnt - 1), 1), np.nan)
        cross = mean @ mean.T
        E = cross.copy(); np.fill_diagonal(E, same_ip)
        for k in range(1, min(KMAX, len(p) - 1) + 1):
            a, b = inv[:-k], inv[k:]
            num_r[k - 1] += (z[:-k] * z[k:]).sum()
            e = E[a, b]
            ok = np.isfinite(e)
            num_g[k - 1] += e[ok].sum()
            n[k - 1] += len(a)
            ns[k - 1] += (a == b).sum()
    r = num_r / n / var; g = num_g / n / var; ps = ns / n
    return r, g, ps, n


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def linfit(x, y):
    A = np.c_[np.ones_like(x), x]
    th, *_ = np.linalg.lstsq(A, y, rcond=None)
    return A @ th, th


def run(name):
    d = c.load_turn(name)
    r, g, ps, n = profiles(d)
    ok = n > 30
    lin_r, th = linfit(ps[ok], r[ok])
    lin_g, _ = linfit(ps[ok], g[ok])
    out = dict(r=r.tolist(), G=g.tolist(), P_same=ps.tolist(), n=n.tolist(),
               R2_linear_Psame_to_real=r2(r[ok], lin_r), R2_general_to_real=r2(r[ok], g[ok]),
               R2_linear_Psame_to_general=r2(g[ok], lin_g), linear_coef=th.tolist())
    print(f"{name:26s} R2 linear->real {out['R2_linear_Psame_to_real']:.3f} | general->real {out['R2_general_to_real']:.3f} | linear->general {out['R2_linear_Psame_to_general']:.3f}")
    (c.OUT / f"r1_theory_general_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for nm in (sys.argv[1:] or c.CORPORA):
        run(nm)
