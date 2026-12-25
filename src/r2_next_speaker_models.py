"""Review round 2, Major comment 5: paired comparisons for the next-speaker test.

Turn level, targets whose speaker has spoken before (as pilot_C_next_speaker).
Models (multinomial logistic regression on label distributions, 5-fold by dialogue):
  prev        p_t
  two_back    p_t, p_{t-1}
  last        p_t, L          (next speaker's most recent own turn)
  mean        p_t, Mx, flag   (mean of the next speaker's earlier turns, L excluded)
  both        p_t, L, Mx, flag
  random      p_t, Rx, flag   (one earlier own turn drawn at random, L excluded)
Paired dialogue-bootstrap intervals (1,000 draws) of cross-entropy differences on the
same test cases: last vs two_back, both vs mean (L beyond the speaker's mean), and
last vs random (cases with at least two earlier own turns). Two-steps-back gain is
also tested for equivalence with a margin of 0.01 nats (90% interval inside +-0.01).
"""
from __future__ import annotations

import json
import sys

import numpy as np

import pilot_A_turnlevel as tl
import r1_common as c
from pilot_C_markov_order import fit_predict

K = 7
SEED = 20261226
NBOOT = 1000
DELTA = 0.01


def build(dialogs, rng):
    X = {m: [] for m in ("prev", "two_back", "last", "mean", "both", "random")}
    Y, G, ABC, REST = [], [], [], []
    for g, (p, spk) in enumerate(dialogs):
        for t in range(1, len(p) - 1):
            n = t + 1
            prev = [s for s in range(n) if spk[s] == spk[n]]
            if not prev:
                continue
            L = p[prev[-1]]; rest = prev[:-1]
            Mx = p[rest].mean(0) if rest else np.zeros(K)
            Rx = p[rng.choice(rest)] if rest else np.zeros(K)
            fl = [0.0 if rest else 1.0]
            X["prev"].append(p[t]); X["two_back"].append(np.r_[p[t], p[t - 1]])
            X["last"].append(np.r_[p[t], L]); X["mean"].append(np.r_[p[t], Mx, fl])
            X["both"].append(np.r_[p[t], L, Mx, fl]); X["random"].append(np.r_[p[t], Rx, fl])
            Y.append(p[n]); G.append(g); ABC.append(spk[t - 1] != spk[n] and spk[t] != spk[n]); REST.append(len(rest) >= 2)
    return {m: np.array(v) for m, v in X.items()}, np.array(Y), np.array(G), np.array(ABC), np.array(REST)


def run(name):
    if name.startswith("emorynlp"):
        dialogs = [(p, s) for p, s in c.load_turn(name)]
    else:
        dialogs = [(cc / np.maximum(cc.sum(1, keepdims=True), 1), s) for cc, s, _ in tl.load_turn(f"{name}__turnfirst")]
    rng = np.random.default_rng(SEED)
    X, Y, G, ABC, REST = build(dialogs, rng)
    ug = np.unique(G); fold = dict(zip(ug, rng.permutation(len(ug)) % 5)); f = np.array([fold[g] for g in G])
    ce = {m: np.zeros(len(Y)) for m in X}
    for k in range(5):
        tr, te = f != k, f == k
        for m in X:
            ce[m][te] = -(Y[te] * np.log(fit_predict(X[m][tr], Y[tr], X[m][te]))).sum(1)
    gi = {g: np.flatnonzero(G == g) for g in ug}
    boot_idx = [np.concatenate([gi[g] for g in rng.choice(ug, len(ug))]) for _ in range(NBOOT)]
    res = {"n": int(len(Y)), "n_ABC": int(ABC.sum())}

    def diff(a, b, mask, label):
        d = np.where(mask, ce[a] - ce[b], np.nan)  # positive: b better than a
        bs = np.array([np.nanmean(d[i]) for i in boot_idx])
        out = dict(mean=float(np.nanmean(d)), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], n=int(mask.sum()))
        res[label] = out
        print(f"  {label:42s} n={out['n']:5d} {out['mean']:+.4f} 95% [{out['ci95'][0]:+.4f},{out['ci95'][1]:+.4f}] 90% [{out['ci90'][0]:+.4f},{out['ci90'][1]:+.4f}]")
        return out

    print(f"== {name}")
    for sub, mask in (("all", np.ones(len(Y), bool)), ("ABC", ABC)):
        diff("prev", "two_back", mask, f"{sub}|gain two_back")
        diff("prev", "last", mask, f"{sub}|gain last")
        diff("two_back", "last", mask, f"{sub}|last minus two_back")
    o = res["ABC|gain two_back"]; res["ABC|two_back_equivalent_within_0.01"] = bool(o["ci90"][0] > -DELTA and o["ci90"][1] < DELTA)
    m = np.ones(len(Y), bool)
    diff("prev", "mean", m, "all|gain mean")
    diff("mean", "both", m, "all|last beyond mean")
    diff("prev", "random", REST, "rest2|gain random earlier turn")
    diff("prev", "last", REST, "rest2|gain last")
    diff("random", "last", REST, "rest2|last minus random")
    diff("mean", "both", REST, "rest2|last beyond mean")
    (c.OUT / f"r2_next_speaker_models_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
