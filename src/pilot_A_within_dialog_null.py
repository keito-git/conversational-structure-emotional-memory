"""Pilot A-2: how much of lag-k emotion covariance is dialog-level composition?

Null: within-dialog permutation (keeps each dialog's emotion composition,
destroys order). Its expected lag-k second moment is computed analytically:
for a dialog with label rows p_1..p_T, the mean over ordered pairs s != t is
((sum p)(sum p)^T - sum p p^T) / (T (T-1)). Each dialog is weighted by its
number of lag-k pairs (T - k), so null and observed use the same weights.

Outputs per lag k:
  share_comp  = ||C_shuf_k||_off / ||C_k||_off  (composition share, off-diagonal)
  excess E_k  = C_k - C_shuf_k  (order-dependent part)
  diag_excess = trace of E_k  (same-category persistence beyond composition)
  rho_E       = <E_k, W0> / <W0, W0>, W0 = C0 - C_shuf_0 (within-dialog static)
  corr_E_static_off: off-diagonal correlation of E_k with W0
Dialog bootstrap (1000) for CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import K, load  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
LAGS = list(range(1, 11))
NBOOT = 1000
SEED = 20261222


def per_dialog(dialogs):
    """Per-dialog sufficient statistics stacked into arrays."""
    D = len(dialogs)
    n_utt = np.zeros(D)
    sp = np.zeros((D, K))
    Snum = np.zeros((D, K, K))
    Sden = np.zeros(D)
    spp_self = np.zeros((D, K, K))
    lag = {k: dict(n=np.zeros(D), pp=np.zeros((D, K, K)), pl=np.zeros((D, K)),
                   pr=np.zeros((D, K)), shuf=np.zeros((D, K, K))) for k in LAGS}
    for i, (c, spk, keep) in enumerate(dialogs):
        R = c.sum(1, keepdims=True)
        p = c / np.maximum(R, 1)
        T = len(p)
        n_utt[i] = T
        sp[i] = p.sum(0)
        ck = c[keep]
        Rk = ck.sum(1)
        w = 1.0 / (Rk * (Rk - 1))
        Snum[i] = np.einsum("t,ti,tj->ij", w, ck, ck) - np.diag((w[:, None] * ck).sum(0))
        Sden[i] = len(ck)
        self_pp = p.T @ p
        spp_self[i] = self_pp
        if T >= 2:
            pair_mean = (np.outer(sp[i], sp[i]) - self_pp) / (T * (T - 1))
        for k in LAGS:
            if T <= k:
                continue
            L, Rr = p[:-k], p[k:]
            lag[k]["n"][i] = T - k
            lag[k]["pp"][i] = L.T @ Rr
            lag[k]["pl"][i] = L.sum(0)
            lag[k]["pr"][i] = Rr.sum(0)
            lag[k]["shuf"][i] = (T - k) * pair_mean
    return dict(n_utt=n_utt, sp=sp, Snum=Snum, Sden=Sden, lag=lag)


def compute(st, w):
    off = ~np.eye(K, dtype=bool)
    mu = (w @ st["sp"]) / (w @ st["n_utt"])
    S = np.tensordot(w, st["Snum"], 1) / (w @ st["Sden"])
    mm = np.outer(mu, mu)
    C0 = S - mm
    out = {}
    W0 = None
    for k in LAGS:
        L = st["lag"][k]
        n = w @ L["n"]
        Tk = np.tensordot(w, L["pp"], 1) / n
        Sh = np.tensordot(w, L["shuf"], 1) / n
        Ck = Tk - mm
        Ck_sh = Sh - mm
        E = Ck - Ck_sh
        if W0 is None:
            # within-dialog static covariance: static agreement minus composition
            # (use lag-1 weighting for composition; differences across k are small)
            W0 = C0 - Ck_sh
        share = float(np.linalg.norm(Ck_sh[off]) / np.linalg.norm(Ck[off]))
        share_diag = float(np.trace(Ck_sh) / np.trace(Ck))
        rhoE = float((E * W0).sum() / (W0 * W0).sum())
        cE = float(np.corrcoef(E[off], W0[off])[0, 1])
        cSh = float(np.corrcoef(Ck_sh[off], C0[off])[0, 1])
        # lift-scale: does the order-dependent excess carry the static lift pattern?
        lift_s = np.log2(np.maximum(S, 1e-12) / mm)
        lift_ex = np.log2(np.maximum(Tk, 1e-12) / np.maximum(Sh, 1e-12))
        cLift = float(np.corrcoef(lift_ex[off], lift_s[off])[0, 1])
        out[k] = dict(share_comp_off=share, share_comp_diag=share_diag, rho_E=rhoE,
                      corr_E_static_off=cE, corr_shuf_static_off=cSh,
                      corr_liftexcess_static_off=cLift,
                      trace_E=float(np.trace(E)), norm_E_off=float(np.linalg.norm(E[off])),
                      E=E.tolist())
    return out


def run(name):
    dialogs = load(name)
    st = per_dialog(dialogs)
    D = len(dialogs)
    point = compute(st, np.ones(D))
    rng = np.random.default_rng(SEED)
    keys = ["share_comp_off", "share_comp_diag", "rho_E", "corr_E_static_off",
            "corr_liftexcess_static_off", "trace_E"]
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
        # decay test for the order-dependent part: rho_E(k) vs rho_E(1)^k
    r1 = point[1]["rho_E"]
    point["geom_pred"] = {k: r1 ** k for k in LAGS}
    point["n_dialogs"] = D
    (OUT / f"pilot_A2_{name}.json").write_text(json.dumps(point, indent=1))
    print(f"== {name} (D={D})")
    for k in LAGS:
        p = point[k]; c = p["ci95"]
        print(f" k{k:2d} comp_share_off={p['share_comp_off']:.2f}[{c['share_comp_off'][0]:.2f},{c['share_comp_off'][1]:.2f}]"
              f" comp_share_diag={p['share_comp_diag']:.2f}"
              f" rho_E={p['rho_E']:.3f}[{c['rho_E'][0]:.3f},{c['rho_E'][1]:.3f}] geom={r1**k:.3f}"
              f" corrE~W0={p['corr_E_static_off']:.2f}[{c['corr_E_static_off'][0]:.2f},{c['corr_E_static_off'][1]:.2f}]"
              f" liftEx~static={p['corr_liftexcess_static_off']:.2f}")


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
