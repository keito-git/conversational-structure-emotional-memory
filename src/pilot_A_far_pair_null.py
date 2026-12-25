"""Pilot A-3: composition null estimated from far within-dialog pairs only.

The all-pairs within-dialog permutation null (pilot_A_within_dialog_null.py)
contains the short-lag pairs themselves, so the excess sums to ~0 over lags.
Here the dialog-composition baseline B_d is the mean of p_s p_t^T over pairs
with |s - t| >= FAR inside dialog d. Only dialogs with T >= MIN_T are used,
and both observed and null use the same dialogs and weights (T - k).

E_k = C_k - B (order-dependent part at lag k), reported for k = 1..FAR-1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import K, load  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
FAR = 5
MIN_T = 10
LAGS = list(range(1, FAR))
NBOOT = 1000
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
        # far-pair mean (ordered pairs, both directions)
        G = p @ p.T  # not needed; build sum of outer products for |s-t|>=FAR
        far = np.zeros((K, K))
        nfar = 0
        for d in range(FAR, T):
            far += p[:-d].T @ p[d:] + p[d:].T @ p[:-d]
            nfar += 2 * (T - d)
        Bd = far / nfar
        lag = {}
        for k in LAGS:
            lag[k] = (T - k, p[:-k].T @ p[k:], p[:-k].sum(0), p[k:].sum(0))
        rows.append(dict(T=T, sp=p.sum(0), Snum=Snum, Sden=len(ck), Bd=Bd, lag=lag))
    st = dict(
        T=np.array([r["T"] for r in rows], float),
        sp=np.stack([r["sp"] for r in rows]),
        Snum=np.stack([r["Snum"] for r in rows]),
        Sden=np.array([r["Sden"] for r in rows], float),
        Bd=np.stack([r["Bd"] for r in rows]),
    )
    for k in LAGS:
        st[k] = dict(n=np.array([r["lag"][k][0] for r in rows], float),
                     pp=np.stack([r["lag"][k][1] for r in rows]))
    return st


def compute(st, w):
    off = ~np.eye(K, dtype=bool)
    mu = (w @ st["sp"]) / (w @ st["T"])
    mm = np.outer(mu, mu)
    S = np.tensordot(w, st["Snum"], 1) / (w @ st["Sden"])
    C0 = S - mm
    out = {}
    for k in LAGS:
        wn = w * st[k]["n"]
        Tk = np.tensordot(w, st[k]["pp"], 1) / wn.sum()
        B = np.tensordot(wn, st["Bd"], 1) / wn.sum()
        Ck, Bc = Tk - mm, B - mm
        E = Ck - Bc
        W0 = C0 - Bc
        out[k] = dict(
            share_comp_off=float(np.linalg.norm(Bc[off]) / np.linalg.norm(Ck[off])),
            share_comp_diag=float(np.trace(Bc) / np.trace(Ck)),
            rho_E=float((E * W0).sum() / (W0 * W0).sum()),
            corr_E_static_off=float(np.corrcoef(E[off], W0[off])[0, 1]),
            corr_B_static_off=float(np.corrcoef(Bc[off], C0[off])[0, 1]),
            trace_E=float(np.trace(E)),
            asym_E=float(np.linalg.norm(E - E.T) / np.linalg.norm(E)),
            E=E.tolist(), B=Bc.tolist(),
        )
    return out


def run(name):
    st = per_dialog(load(name))
    D = len(st["T"])
    point = compute(st, np.ones(D))
    rng = np.random.default_rng(SEED)
    keys = ["share_comp_off", "share_comp_diag", "rho_E", "corr_E_static_off",
            "corr_B_static_off", "trace_E"]
    boot = {k: {m: [] for m in keys} for k in LAGS}
    for _ in range(NBOOT):
        w = rng.multinomial(D, np.ones(D) / D).astype(float)
        b = compute(st, w)
        for k in LAGS:
            for m in keys:
                boot[k][m].append(b[k][m])
    for k in LAGS:
        point[k]["ci95"] = {m: [float(np.nanpercentile(boot[k][m], 2.5)),
                                float(np.nanpercentile(boot[k][m], 97.5))] for m in keys}
    point["n_dialogs"] = D
    point["far"], point["min_T"] = FAR, MIN_T
    (OUT / f"pilot_A3_{name}.json").write_text(json.dumps(point, indent=1))
    print(f"== {name} (dialogs with T>={MIN_T}: {D})")
    for k in LAGS:
        p, c = point[k], point[k]["ci95"]
        f = lambda m: f"{p[m]:.2f}[{c[m][0]:.2f},{c[m][1]:.2f}]"
        print(f" k{k} comp_share_off={f('share_comp_off')} comp_share_diag={f('share_comp_diag')}"
              f" rho_E={f('rho_E')} corrE~W0={f('corr_E_static_off')} corrB~C0={f('corr_B_static_off')}"
              f" asymE={p['asym_E']:.2f}")


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
