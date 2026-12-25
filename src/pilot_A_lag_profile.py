"""Pilot A-4: lag profile of temporal covariance and component models.

For long dialogs (T >= MIN_T), compute the projection of the lag-k covariance
onto the static covariance C0, r_k = <C_k, C0>/<C0, C0>, for k = 1..KMAX
(off-diagonal and diagonal parts separately; 'all' uses the full matrix).

Fit three nested models to r_k by least squares:
  M1: r_k = a * alpha^k                          (pure persistence)
  M2: r_k = b + a * alpha^k                      (composition + short persistence)
  M3: r_k = b + a * alpha^k + d * delta^k        (composition + short + slow drift)
Model choice by dialog-bootstrap prediction error on held-out dialogs
(2-fold split, repeated), and AIC on the full sample.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import K, load  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
MIN_T = 20
KMAX = 15
NSPLIT = 200
SEED = 20261222


def per_dialog(dialogs):
    rows = []
    for c, spk, keep in dialogs:
        R = c.sum(1, keepdims=True)
        p = c / np.maximum(R, 1)
        T = len(p)
        if T < MIN_T:
            continue
        ck = c[keep]
        Rk = ck.sum(1)
        w = 1.0 / (Rk * (Rk - 1))
        Snum = np.einsum("t,ti,tj->ij", w, ck, ck) - np.diag((w[:, None] * ck).sum(0))
        pp = np.stack([p[:-k].T @ p[k:] for k in range(1, KMAX + 1)])
        n = np.array([T - k for k in range(1, KMAX + 1)], float)
        rows.append((T, p.sum(0), Snum, len(ck), pp, n))
    T = np.array([r[0] for r in rows], float)
    return dict(T=T, sp=np.stack([r[1] for r in rows]), Snum=np.stack([r[2] for r in rows]),
                Sden=np.array([r[3] for r in rows], float), pp=np.stack([r[4] for r in rows]),
                n=np.stack([r[5] for r in rows]))


def profile(st, idx):
    mu = st["sp"][idx].sum(0) / st["T"][idx].sum()
    mm = np.outer(mu, mu)
    C0 = st["Snum"][idx].sum(0) / st["Sden"][idx].sum() - mm
    Ck = st["pp"][idx].sum(0) / st["n"][idx].sum(0)[:, None, None] - mm
    off = ~np.eye(K, dtype=bool)
    r_all = np.einsum("kij,ij->k", Ck, C0) / (C0 * C0).sum()
    r_off = (Ck[:, off] @ C0[off]) / (C0[off] ** 2).sum()
    return r_all, r_off


def f1(th, k): return th[0] * th[1] ** k
def f2(th, k): return th[2] + th[0] * th[1] ** k
def f3(th, k): return th[2] + th[0] * th[1] ** k + th[3] * th[4] ** k


MODELS = {
    "M1": (f1, [0.5, 0.5], ([0, 0], [5, 1])),
    "M2": (f2, [0.3, 0.3, 0.1], ([0, 0, -1], [5, 1, 1])),
    "M3": (f3, [0.3, 0.2, 0.05, 0.2, 0.9], ([0, 0, -1, 0, 0], [5, 0.99, 1, 5, 1])),
}


def fit(name, r, k):
    f, x0, bnd = MODELS[name]
    best = None
    for s in range(5):
        x = np.array(x0) * (1 + 0.3 * s * np.random.default_rng(s).standard_normal(len(x0)))
        x = np.clip(x, np.array(bnd[0]) + 1e-6, np.array(bnd[1]) - 1e-6)
        res = least_squares(lambda th: f(th, k) - r, x, bounds=bnd)
        if best is None or res.cost < best.cost:
            best = res
    return best.x, f


def run(name):
    st = per_dialog(load(name))
    D = len(st["T"])
    k = np.arange(1, KMAX + 1, dtype=float)
    out = {"n_dialogs": D}
    for part in ("all", "off"):
        r = profile(st, np.arange(D))[0 if part == "all" else 1]
        res = {"r": r.tolist()}
        for m in MODELS:
            th, f = fit(m, r, k)
            rss = float(((f(th, k) - r) ** 2).sum())
            res[m] = {"theta": th.tolist(), "rss": rss,
                      "aic": float(KMAX * np.log(rss / KMAX) + 2 * len(th))}
        # held-out prediction error: fit on half of dialogs, evaluate on other half
        rng = np.random.default_rng(SEED)
        err = {m: [] for m in MODELS}
        for _ in range(NSPLIT):
            perm = rng.permutation(D)
            a, b = perm[: D // 2], perm[D // 2:]
            ra = profile(st, a)[0 if part == "all" else 1]
            rb = profile(st, b)[0 if part == "all" else 1]
            for m in MODELS:
                th, f = fit(m, ra, k)
                err[m].append(float(((f(th, k) - rb) ** 2).mean()))
        res["heldout_mse"] = {m: [float(np.mean(v)), float(np.percentile(v, 2.5)),
                                  float(np.percentile(v, 97.5))] for m, v in err.items()}
        res["M3_better_than_M2_frac"] = float(np.mean(np.array(err["M3"]) < np.array(err["M2"])))
        res["M2_better_than_M1_frac"] = float(np.mean(np.array(err["M2"]) < np.array(err["M1"])))
        out[part] = res
    (OUT / f"pilot_A4_{name}.json").write_text(json.dumps(out, indent=1))
    print(f"== {name} (T>={MIN_T}: {D} dialogs)")
    for part in ("all", "off"):
        R = out[part]
        print(f" [{part}] r_k:", " ".join(f"{x:.3f}" for x in R["r"]))
        for m in MODELS:
            print(f"   {m} theta={np.round(R[m]['theta'], 3).tolist()} AIC={R[m]['aic']:.1f}"
                  f" heldoutMSE={R['heldout_mse'][m][0]:.2e}")
        print(f"   P(M2<M1)={R['M2_better_than_M1_frac']:.2f} P(M3<M2)={R['M3_better_than_M2_frac']:.2f}")


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
