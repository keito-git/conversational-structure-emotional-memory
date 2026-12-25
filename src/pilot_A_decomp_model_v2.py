"""Paper A theory, step 2 (v2). v1 failed validation: on the memoryless world
W1 it returned D, P > 0, because long-lag pairs come only from long dialogues
(length selection) and because shuffling within a finite dialogue biases
same-speaker covariances. v2 uses W1 as the baseline that shares both biases:
  heterogeneity profile  h(k) = E_W1[r(k)]  (per dialogue, averaged over NW worlds)
  temporal excess        d(k) = r_real(k) - h(k)
and fits only the temporal parts to d:
  d_s(k) = D e^{-(k-1)/tau_d} + P e^{-(k-2)/tau_p}   (self part counted from lag 2,
           the first lag at which a speaker can follow herself at turn level)
  d_o(k) = D e^{-(k-1)/tau_d} + kappa 1[k=1]
Validation: an independent W1 world treated as 'real' must give D=P=kappa~0.
Shares of r_o(1) and of the first same-speaker lag: heterogeneity h / r,
drift, self, partner from the fitted excess.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl  # noqa: E402
from pilot_A_decomp_model import KMAX, per_dialog, w1  # noqa: E402

NW = 50
NBOOT = 300
OUT = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(20261223)
K = np.arange(1, KMAX + 1)


def prof(A, var):
    t = A.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return t[..., 0] / t[..., 1] / var, t[..., 1]


def fit(Areal, Abase, var):
    r, n = prof(Areal, var)
    h, _ = prof(Abase, var)
    d = r - h
    ok = (n > 30) & np.isfinite(d)
    w = np.sqrt(n)

    def model(th):
        D, td, P, tp, kap = th
        ds = D * np.exp(-(K - 1) / td) + P * np.exp(-np.maximum(K - 2, 0) / tp)
        do = D * np.exp(-(K - 1) / td) + kap * (K == 1)
        return np.stack([ds, do], 1)

    def res(th):
        return ((model(th) - np.nan_to_num(d)) * w)[ok]

    best = None
    for td0 in (2.0, 10.0):
        for tp0 in (1.0, 4.0):
            for meth in ("trf", "dogbox"):
                try:
                    s = least_squares(res, [0.03, td0, 0.03, tp0, 0.02], bounds=([0, 0.5, 0, 0.5, 0], [1, 200, 1, 50, 1]), method=meth)
                    break
                except ValueError:
                    s = None
            if s is not None:
                best = s if best is None or s.cost < best.cost else best
    D, td, P, tp, kap = best.x
    out = dict(D=D, tau_d=td, P=P, tau_p=tp, kappa=kap, r_o1=r[0, 1], h_o1=h[0, 1])
    out["share_o1"] = dict(heterogeneity=h[0, 1] / r[0, 1], drift=D / r[0, 1], partner=kap / r[0, 1])
    if ok[:, 0].any():
        ks = int(np.flatnonzero(ok[:, 0])[0]) + 1
        e, f = np.exp(-(ks - 1) / td), np.exp(-max(ks - 2, 0) / tp)
        out.update(first_same_lag=ks, r_s=r[ks - 1, 0], h_s=h[ks - 1, 0])
        out["share_s"] = dict(heterogeneity=h[ks - 1, 0] / r[ks - 1, 0], drift=D * e / r[ks - 1, 0], self=P * f / r[ks - 1, 0])
    return {k: (float(v) if not isinstance(v, dict) else {a: float(b) for a, b in v.items()}) for k, v in out.items()}


def run(nm):
    T, S = [], []
    for c, spk, keep in tl.base.load(f"{nm}__turnfirst"):
        T.append(c / np.maximum(c.sum(1, keepdims=True), 1)); S.append(np.asarray(spk))
    allx = np.concatenate(T); mt = allx.mean(0); var = ((allx - mt) ** 2).sum(1).mean()
    Areal = per_dialog(T, S, mt)
    Abase = np.mean([per_dialog(w1(T, S), S, mt) for _ in range(NW)], axis=0)
    est = fit(Areal, Abase, var)
    boots = []
    for _ in range(NBOOT):
        i = rng.integers(0, len(T), len(T))
        boots.append(fit(Areal[i], Abase[i], var))
    def ci(get):
        v = [get(b) for b in boots]
        v = [x for x in v if x is not None]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    valid = [fit(per_dialog(w1(T, S), S, mt), Abase, var) for _ in range(10)]
    print(f"== {nm} (dialogs={len(T)})")
    for k in ("D", "tau_d", "P", "tau_p", "kappa"):
        print(f"   {k:6s} {est[k]:+.3f} {ci(lambda b: b[k])}")
    print(f"   partner lag1 r={est['r_o1']:.3f}: " + ", ".join(f"{c}={v:.2f} {np.round(ci(lambda b: b['share_o1'][c]),2).tolist()}" for c, v in est["share_o1"].items()))
    if "share_s" in est:
        print(f"   same lag{int(est['first_same_lag'])} r={est['r_s']:.3f}: " + ", ".join(f"{c}={v:.2f} {np.round(ci(lambda b: b['share_s'][c] if 'share_s' in b else None),2).tolist()}" for c, v in est["share_s"].items()))
    print("   validation (W1 as real, 10 worlds): " + ", ".join(f"{k}={np.mean([v[k] for v in valid]):.4f} (max {np.max([v[k] for v in valid]):.4f})" for k in ("D", "P", "kappa")))
    (OUT / f"pilot_A_decomp_model_v2_{nm}.json").write_text(json.dumps(dict(est=est, valid=valid), indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
