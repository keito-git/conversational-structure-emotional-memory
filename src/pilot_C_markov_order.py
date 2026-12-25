"""Pilot C-1: is the current emotion category a sufficient state?

Turn level (first utterance of each speaker run). Predict the label
distribution of turn t+1 (soft target, cross-entropy) from:
  F0  marginal only (intercept)
  F1  p_t                                   (first-order chain on categories)
  F2  p_t, p_{t-1}                          (second order)
  F3  p_t, speaker state of the t+1 speaker (mean of that speaker's earlier
      turns in the dialogue, plus a 'no earlier turn' flag)
  F4  p_t, p_{t-1}, speaker state
Multinomial logistic regression on soft targets (sample weights = target
mass per class). 5-fold split by dialogue. Report held-out cross-entropy and
the gain of each model over F1 with a dialogue bootstrap CI.
Only turns t+1 with t-1 available (third turn onward) are used, for all models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl  # noqa: E402
from pilot_A_static_vs_temporal import K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
SEED = 20261222
NBOOT = 1000


def build(name):
    X = {m: [] for m in ("F0", "F1", "F2", "F3", "F4")}
    Y, G = [], []
    for g, (c, spk, keep) in enumerate(tl.base.load(name)):
        p = c / np.maximum(c.sum(1, keepdims=True), 1)
        T = len(p)
        for t in range(1, T - 1):
            nxt = t + 1
            prev = [s for s in range(nxt) if spk[s] == spk[nxt]]
            st = p[prev].mean(0) if prev else np.zeros(K)
            flag = [0.0 if prev else 1.0]
            X["F0"].append(np.zeros(1))
            X["F1"].append(p[t])
            X["F2"].append(np.r_[p[t], p[t - 1]])
            X["F3"].append(np.r_[p[t], st, flag])
            X["F4"].append(np.r_[p[t], p[t - 1], st, flag])
            Y.append(p[nxt]); G.append(g)
    return {m: np.array(v) for m, v in X.items()}, np.array(Y), np.array(G)


def fit_predict(Xtr, Ytr, Xte):
    n = len(Xtr)
    Xr = np.repeat(Xtr, K, axis=0)
    yr = np.tile(np.arange(K), n)
    wr = Ytr.reshape(-1)
    m = wr > 0
    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(Xr[m], yr[m], sample_weight=wr[m])
    P = np.full((len(Xte), K), 1e-9)
    P[:, clf.classes_] = clf.predict_proba(Xte)
    return P / P.sum(1, keepdims=True)


def run(name):
    X, Y, G = build(name)
    rng = np.random.default_rng(SEED)
    ug = np.unique(G)
    fold = dict(zip(ug, rng.permutation(len(ug)) % 5))
    f = np.array([fold[g] for g in G])
    ce = {m: np.zeros(len(Y)) for m in X}
    for k in range(5):
        tr, te = f != k, f == k
        for m in X:
            P = fit_predict(X[m][tr], Y[tr], X[m][te])
            ce[m][te] = -(Y[te] * np.log(P)).sum(1)
    # dialogue bootstrap of mean CE differences vs F1
    gi = {g: np.flatnonzero(G == g) for g in ug}
    res = {"n": int(len(Y)), "n_dialogs": int(len(ug)), "ce": {m: float(v.mean()) for m, v in ce.items()}}
    print(f"== {name}: targets={len(Y)} dialogs={len(ug)}")
    for m in X:
        d = ce["F1"] - ce[m]
        bs = []
        for _ in range(NBOOT):
            s = rng.choice(ug, len(ug))
            idx = np.concatenate([gi[g] for g in s])
            bs.append(d[idx].mean())
        res[f"gain_vs_F1_{m}"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        print(f"   {m}: CE={ce[m].mean():.4f}  gain over F1={d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    (OUT / f"pilot_C1_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(f"{nm}__turnfirst")
