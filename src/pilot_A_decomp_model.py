"""Paper A theory, step 2: estimate the components of the lag profile.

Turn level. For lags k = 1..KMAX, separately for pairs with the same speaker
(s) and a different speaker (o), the normalised autocovariance r_s(k), r_o(k).
Model (all coefficients >= 0 except the constants):
  r_s(k) = H_s + D e^{-(k-1)/tau_d} + P e^{-(k-1)/tau_p}
  r_o(k) = H_o + D e^{-(k-1)/tau_d} + kappa 1[k = 1]
  H_s, H_o  : flat heterogeneity levels (memoryless speaker / dialogue states)
  D, tau_d  : slow change shared by all pairs (drift within the dialogue)
  P, tau_p  : extra persistence of a speaker's own state
  kappa     : excess coupling with the partner's immediately next turn
Weighted least squares (weights = pair counts). CIs: dialogue bootstrap.
Validation: the same fit on world W1 (each speaker's turns shuffled within
the dialogue) should return D, P, kappa ~ 0.
Reported shares: decomposition of r(1) (partner) and r(2) / first same lag.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl  # noqa: E402

KMAX = 16
NBOOT = 300
OUT = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(20261222)


def per_dialog(T, S, mt):
    """Arrays [n_dialog, KMAX, 2(same, other), 2(sum, count)]."""
    A = np.zeros((len(T), KMAX, 2, 2))
    for i, (x, s) in enumerate(zip(T, S)):
        z = x - mt
        for k in range(1, min(KMAX, len(x) - 1) + 1):
            prod = (z[:-k] * z[k:]).sum(1)
            same = s[:-k] == s[k:]
            A[i, k - 1, 0] = prod[same].sum(), same.sum()
            A[i, k - 1, 1] = prod[~same].sum(), (~same).sum()
    return A


def fit(A, var):
    tot = A.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = tot[..., 0] / tot[..., 1] / var
    w = np.sqrt(tot[..., 1])
    k = np.arange(1, KMAX + 1)
    ok = (tot[..., 1] > 30) & np.isfinite(r)

    def model(th):
        Hs, Ho, D, td, P, tp, kap = th
        rs = Hs + D * np.exp(-(k - 1) / td) + P * np.exp(-(k - 1) / tp)
        ro = Ho + D * np.exp(-(k - 1) / td) + kap * (k == 1)
        return np.stack([rs, ro], 1)

    def resid(th):
        return ((model(th) - np.nan_to_num(r)) * w)[ok]

    best = None
    for td0 in (3.0, 10.0):
        for tp0 in (1.0, 4.0):
            th0 = [0.1, 0.05, 0.05, td0, 0.05, tp0, 0.02]
            lo = [-1, -1, 0, 0.5, 0, 0.3, 0]
            hi = [1, 1, 1, 200, 1, 50, 1]
            s = least_squares(resid, th0, bounds=(lo, hi))
            if best is None or s.cost < best.cost:
                best = s
    th = best.x
    m = model(th)
    names = ["H_s", "H_o", "D", "tau_d", "P", "tau_p", "kappa"]
    out = dict(zip(names, map(float, th)))
    # decomposition of partner lag-1 and of the first same-speaker lag
    ks = int(np.flatnonzero(ok[:, 0])[0]) + 1 if ok[:, 0].any() else None
    out["r_o1"] = float(r[0, 1])
    out["share_o1"] = {"heterogeneity": th[1] / m[0, 1], "drift": th[2] / m[0, 1], "partner": th[6] / m[0, 1]}
    if ks:
        e = np.exp(-(ks - 1) / th[3]); f = np.exp(-(ks - 1) / th[5])
        out["first_same_lag"] = ks
        out["r_s_first"] = float(r[ks - 1, 0])
        out["share_s"] = {"heterogeneity": th[0] / m[ks - 1, 0], "drift": th[2] * e / m[ks - 1, 0], "self": th[4] * f / m[ks - 1, 0]}
    out["wrmse"] = float(np.sqrt((resid(th) ** 2).sum() / (w[ok] ** 2).sum()))
    return out


def w1(T, S):
    out = []
    for x, s in zip(T, S):
        y = x.copy()
        for sp in np.unique(s):
            idx = np.flatnonzero(s == sp)
            y[idx] = x[rng.permutation(idx)]
        out.append(y)
    return out


def run(nm):
    T, S = [], []
    for c, spk, keep in tl.base.load(f"{nm}__turnfirst"):
        T.append(c / np.maximum(c.sum(1, keepdims=True), 1)); S.append(np.asarray(spk))
    allx = np.concatenate(T)
    mt = allx.mean(0)
    var = ((allx - mt) ** 2).sum(1).mean()
    A = per_dialog(T, S, mt)
    est = fit(A, var)
    boots = [fit(A[rng.integers(0, len(A), len(A))], var) for _ in range(NBOOT)]
    ci = {}
    for key in ("H_s", "H_o", "D", "tau_d", "P", "tau_p", "kappa"):
        v = [b[key] for b in boots]
        ci[key] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for grp in ("share_o1", "share_s"):
        if grp in est:
            for c in est[grp]:
                v = [b[grp][c] for b in boots if grp in b]
                ci[f"{grp}.{c}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    valid = [fit(per_dialog(w1(T, S), S, mt), var) for _ in range(20)]
    vmean = {k: float(np.mean([v[k] for v in valid])) for k in ("D", "P", "kappa")}
    print(f"== {nm} (dialogs={len(T)}) wRMSE={est['wrmse']:.4f}")
    for key in ("H_s", "H_o", "D", "tau_d", "P", "tau_p", "kappa"):
        print(f"   {key:6s} {est[key]:+.3f} [{ci[key][0]:+.3f},{ci[key][1]:+.3f}]")
    print(f"   partner lag1 r={est['r_o1']:.3f}: " + ", ".join(f"{c}={v:.2f} [{ci['share_o1.'+c][0]:.2f},{ci['share_o1.'+c][1]:.2f}]" for c, v in est["share_o1"].items()))
    if "share_s" in est:
        print(f"   same lag{est['first_same_lag']} r={est['r_s_first']:.3f}: " + ", ".join(f"{c}={v:.2f} [{ci['share_s.'+c][0]:.2f},{ci['share_s.'+c][1]:.2f}]" for c, v in est["share_s"].items()))
    print(f"   validation on W1 (20 worlds): D={vmean['D']:.3f} P={vmean['P']:.3f} kappa={vmean['kappa']:.3f}")
    (OUT / f"pilot_A_decomp_model_{nm}.json").write_text(json.dumps(dict(est=est, ci=ci, w1=vmean), indent=1, default=float))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
