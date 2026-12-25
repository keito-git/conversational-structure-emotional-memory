"""Review round 3, Major comment 6: is the last own turn special, or is it one more
observation of the speaker's state?

Targets whose speaker has at least three earlier turns. Let rest = earlier own turns
without the last one L, and draw one turn R0 from rest at random. The base information is
the mean of rest without R0, so both models below see the same number of own turns:
  base_last   : p_t, mean(rest \ R0), L
  base_random : p_t, mean(rest \ R0), R0
The paired difference of held-out cross-entropy (base_random - base_last) is the added
value of recency at a fixed amount of information (1,000 dialogue bootstrap draws).
"""
from __future__ import annotations

import json
import sys

import numpy as np

import pilot_A_turnlevel as tl
import r1_common as c
from pilot_C_markov_order import fit_predict

K = 7
SEED = 20261227
NBOOT = 1000


def run(name):
    if name.startswith("emorynlp"):
        dialogs = c.load_turn(name)
    else:
        dialogs = [(cc / np.maximum(cc.sum(1, keepdims=True), 1), s) for cc, s, _ in tl.load_turn(f"{name}__turnfirst")]
    rng = np.random.default_rng(SEED)
    X = {"base": [], "base_last": [], "base_random": []}; Y, G = [], []
    for g, (p, spk) in enumerate(dialogs):
        for t in range(1, len(p) - 1):
            n = t + 1
            prev = [s for s in range(n) if spk[s] == spk[n]]
            if len(prev) < 3:
                continue
            L = p[prev[-1]]; rest = prev[:-1]
            r0 = rest[rng.integers(len(rest))]; others = [s for s in rest if s != r0]
            base = p[others].mean(0)
            X["base"].append(np.r_[p[t], base]); X["base_last"].append(np.r_[p[t], base, L]); X["base_random"].append(np.r_[p[t], base, p[r0]])
            Y.append(p[n]); G.append(g)
    X = {k: np.array(v) for k, v in X.items()}; Y = np.array(Y); G = np.array(G)
    ug = np.unique(G); fold = dict(zip(ug, rng.permutation(len(ug)) % 5)); f = np.array([fold[x] for x in G])
    ce = {m: np.zeros(len(Y)) for m in X}
    for k in range(5):
        tr, te = f != k, f == k
        for m in X:
            ce[m][te] = -(Y[te] * np.log(fit_predict(X[m][tr], Y[tr], X[m][te]))).sum(1)
    gi = {x: np.flatnonzero(G == x) for x in ug}
    bidx = [np.concatenate([gi[x] for x in rng.choice(ug, len(ug))]) for _ in range(NBOOT)]
    res = {"n": int(len(Y))}
    for lab, (a, b) in {"gain_last": ("base", "base_last"), "gain_random": ("base", "base_random"), "last_minus_random": ("base_random", "base_last")}.items():
        d = ce[a] - ce[b]; bs = [d[i].mean() for i in bidx]
        res[lab] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    print(name, json.dumps(res), flush=True)
    (c.OUT / f"r3_next_speaker_matched_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
