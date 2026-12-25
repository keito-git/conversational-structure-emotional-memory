"""Review round 3, Major comment 1: unit of analysis for the transition lifts.

Utterance level: all adjacent utterances, including those within a multi-utterance turn
(as in our earlier work and Table 2). Turn level: adjacent turns, each represented by its
first utterance (as all other statistics). For N0, N1, W1, W2 (100 draws, turns moved as
units) we report the correlation and slope of the null lifts on the real lifts at both
levels, and the share of utterance-level adjacent pairs that lie within one turn.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c
from pilot_A_null_worlds import OFF, turns
from r1_nested_nulls import SEED, world

NW = 100


def lifts(W):
    out = {}
    for level in ("utt", "turn"):
        A, B, allp = [], [], []
        for tl in W:
            P = np.concatenate([b for _, b in tl]) if level == "utt" else np.stack([b[0] for _, b in tl])
            allp.append(P)
            if len(P) > 1:
                A.append(P[:-1]); B.append(P[1:])
        A, B = np.concatenate(A), np.concatenate(B)
        M = A.T @ B / len(A); mu = np.concatenate(allp).mean(0)
        out[level] = np.log2(np.maximum(M, 1e-12) / np.outer(mu, mu))[OFF]
    return out


def run(name):
    d = c.load_utt(name); rng = np.random.default_rng(SEED)
    TL = [turns(p, s) for p, s in d]
    n_utt_pairs = sum(sum(len(b) for _, b in tl) - 1 for tl in TL if sum(len(b) for _, b in tl) > 1)
    n_within = sum(sum(len(b) - 1 for _, b in tl) for tl in TL)
    real = lifts(world(d, "real", rng))
    res = {"share_within_turn_pairs": n_within / n_utt_pairs, "corr_utt_turn_real": float(np.corrcoef(real["utt"], real["turn"])[0, 1])}
    for kind in ("N0", "N1", "W1", "W2"):
        rs = {"utt": [], "turn": []}
        for _ in range(NW):
            L = lifts(world(d, kind, rng))
            for lv in rs:
                rs[lv].append((np.corrcoef(real[lv], L[lv])[0, 1], np.polyfit(real[lv], L[lv], 1)[0]))
        res[kind] = {lv: dict(corr=float(np.mean([x[0] for x in v])), slope=float(np.mean([x[1] for x in v]))) for lv, v in rs.items()}
    print(name, json.dumps(res), flush=True)
    (c.OUT / f"r3_lift_units_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
