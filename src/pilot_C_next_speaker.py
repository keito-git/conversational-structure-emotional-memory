"""External review 2, item 4 (paper C merged into A): is the 2nd-order gain
'memory of two turns ago' or 'the next speaker's own state'?

Turn level. Target: label distribution of turn t+1. Only targets whose
speaker has spoken before are used (so the speaker's last own turn exists).
Feature sets (all include p_t):
  G1 p_t
  G2 p_t, p_{t-1}
  G3 p_t, L   (L = next speaker's most recent own turn)
  G4 p_t, Mx  (Mx = mean of next speaker's earlier own turns EXCLUDING L,
               plus a flag when there is none)
  G5 p_t, L, Mx
  G6 p_t, p_{t-1}, L, Mx
In multi-party dialogues the speaker of t-1 is often not the next speaker,
so p_{t-1} and L differ. Gains are reported separately for targets where
spk(t-1) == spk(t+1) ('ABA') and where it differs ('ABC'), and for the
lag of L (how many turns back the next speaker last spoke).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl  # noqa: E402
from pilot_A_static_vs_temporal import K  # noqa: E402
from pilot_C_markov_order import fit_predict  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
SEED = 20261222
NBOOT = 1000
MODELS = ("G1", "G2", "G3", "G4", "G5", "G6")


def build(name):
    X = {m: [] for m in MODELS}
    Y, G, ABA, LAG = [], [], [], []
    for g, (c, spk, keep) in enumerate(tl.base.load(name)):
        p = c / np.maximum(c.sum(1, keepdims=True), 1)
        for t in range(1, len(p) - 1):
            n = t + 1
            prev = [s for s in range(n) if spk[s] == spk[n]]
            if not prev:
                continue
            L = p[prev[-1]]
            rest = prev[:-1]
            Mx = p[rest].mean(0) if rest else np.zeros(K)
            fl = [0.0 if rest else 1.0]
            X["G1"].append(p[t])
            X["G2"].append(np.r_[p[t], p[t - 1]])
            X["G3"].append(np.r_[p[t], L])
            X["G4"].append(np.r_[p[t], Mx, fl])
            X["G5"].append(np.r_[p[t], L, Mx, fl])
            X["G6"].append(np.r_[p[t], p[t - 1], L, Mx, fl])
            Y.append(p[n]); G.append(g); ABA.append(spk[t - 1] == spk[n]); LAG.append(n - prev[-1])
    return {m: np.array(v) for m, v in X.items()}, np.array(Y), np.array(G), np.array(ABA), np.array(LAG)


def run(name):
    X, Y, G, ABA, LAG = build(name)
    rng = np.random.default_rng(SEED)
    ug = np.unique(G)
    fold = dict(zip(ug, rng.permutation(len(ug)) % 5))
    f = np.array([fold[g] for g in G])
    ce = {m: np.zeros(len(Y)) for m in X}
    for k in range(5):
        tr, te = f != k, f == k
        for m in X:
            ce[m][te] = -(Y[te] * np.log(fit_predict(X[m][tr], Y[tr], X[m][te]))).sum(1)
    gi = {g: np.flatnonzero(G == g) for g in ug}
    res = {"n": int(len(Y)), "share_ABA": float(ABA.mean())}
    print(f"== {name}: targets={len(Y)} dialogs={len(ug)} share ABA={ABA.mean():.2f}")
    comps = {"G2-G1 (two turns ago)": ("G1", "G2"), "G3-G1 (next spk last)": ("G1", "G3"),
             "G5-G3 (+earlier mean)": ("G3", "G5"), "G6-G5 (two turns ago | spk state)": ("G5", "G6")}
    for sub, mask in (("all", np.ones(len(Y), bool)), ("ABA", ABA), ("ABC", ~ABA)):
        if mask.sum() < 200:
            continue
        for lab, (a, b) in comps.items():
            d = np.where(mask, ce[a] - ce[b], np.nan)
            bs = []
            for _ in range(NBOOT):
                idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])
                bs.append(np.nanmean(d[idx]))
            m, lo, hi = np.nanmean(d), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
            res[f"{sub}|{lab}"] = [float(m), float(lo), float(hi), int(mask.sum())]
            print(f"   [{sub:3s} n={mask.sum():6d}] {lab:34s} {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
    # gain of L over G1 by how far back the next speaker last spoke (ABC only)
    for lag in (2, 3, 4, 5):
        mk = (~ABA) & (LAG == lag) if lag < 5 else (~ABA) & (LAG >= 5)
        if mk.sum() >= 100:
            print(f"   [ABC, next speaker last spoke {lag}{'+' if lag==5 else ''} turns back, n={mk.sum()}] G3-G1={np.mean((ce['G1']-ce['G3'])[mk]):+.4f}  G2-G1={np.mean((ce['G1']-ce['G2'])[mk]):+.4f}")
    (OUT / f"pilot_C_next_speaker_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(f"{nm}__turnfirst")
