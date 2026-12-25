"""Review round 4 (manuscript 6), Major comment 5: boundary effects on the direction of
transitions, with matched dialogue sets, more random masks, a paired comparison, and a
decomposition of the antisymmetric part into a net-flow (gradient) part and a cyclic part.

Conditions (turn level, lag 1): 'all' = every pair of every dialogue; 'long' = every pair of
the dialogues with T >= 9 (no removal); 'boundary' = 'long' without the four pairs that touch
the first two or the last two turns; 'random' = 'long' without four random interior pairs
(200 masks, mean share). Each is compared with 5,000 draws of N1.
Paired comparison: the difference a_random - a_boundary on the same dialogues, with a
dialogue bootstrap (500 draws; 10 random masks per draw).
Decomposition: for the pooled antisymmetric part A = (M - M^T)/2, the net-flow part is
G_ij = s_i - s_j with s = A 1 / K, and the cyclic part is A - G (orthogonal to G). For one
dialogue with labels summing to one, (M_d - M_d^T) 1 = y_1 - y_T, so with all pairs the net
flow is fixed by the first and last labels of the dialogues.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c
from r3_asymmetry import K, pair_mask, prep

B = 5000
NMASK = 200
SEED = 20261228


def parts(P, keep):
    A = P[:-1][keep]; Bm = P[1:][keep]
    M = A.T @ Bm / len(A); Dv = np.linalg.norm(M - np.outer(A.mean(0), Bm.mean(0)))
    As = (M - M.T) / 2; s = As.sum(1) / K; G = s[:, None] - s[None, :]; C = As - G
    return np.linalg.norm(As) / Dv, np.linalg.norm(G) / Dv, np.linalg.norm(C) / Dv


def run(name):
    D = c.load_turn(name); P, did, pos, T = prep(D); rng = np.random.default_rng(SEED)
    same = did[:-1] == did[1:]
    masks = {"all": pair_mask(did, pos, T, "all"), "long": same & (T[:-1] >= 9), "boundary": pair_mask(did, pos, T, "boundary")}
    rmasks = [pair_mask(did, pos, T, "random", rng) for _ in range(NMASK)]
    real = {k: parts(P, m) for k, m in masks.items()}
    real["random"] = tuple(np.mean([parts(P, m) for m in rmasks], 0))
    # identity check: net flow of 'all' equals (sum of first labels - sum of last labels) / (2 n_pairs)
    A = P[:-1][masks["all"]]; Bm = P[1:][masks["all"]]; M = A.T @ Bm
    first = np.stack([p[0] for p, _ in D if len(p) > 1]).sum(0); last = np.stack([p[-1] for p, _ in D if len(p) > 1]).sum(0)
    ident_err = float(np.abs((M - M.T).sum(1) - (first - last)).max())
    null = {k: [] for k in real}
    for b in range(B):
        order = np.lexsort((rng.random(len(P)), did)); Pp = P[order]
        for k in ("all", "long", "boundary"):
            null[k].append(parts(Pp, masks[k]))
        null["random"].append(parts(Pp, rmasks[b % NMASK]))
    res = {"identity_max_abs_error": ident_err}
    for k in real:
        nl = np.array(null[k]); r = real[k]
        res[k] = {lab: dict(real=float(r[j]), n1_mean=float(nl[:, j].mean()), n1_q95=float(np.quantile(nl[:, j], 0.95)),
                            p=float((np.sum(nl[:, j] >= r[j]) + 1) / (B + 1))) for j, lab in enumerate(("total", "netflow", "cyclic"))}
    # paired dialogue bootstrap of a_random - a_boundary
    longd = np.unique(did[:-1][masks["long"]]); starts = {d: np.flatnonzero(did == d) for d in longd}
    diffs = []
    for _ in range(500):
        pick = rng.choice(longd, len(longd))
        idx = np.concatenate([starts[d] for d in pick]); Pb = P[idx]; db = np.repeat(np.arange(len(pick)), [len(starts[d]) for d in pick])
        pb = np.concatenate([np.arange(len(starts[d])) for d in pick]); Tb = np.repeat([len(starts[d]) for d in pick], [len(starts[d]) for d in pick])
        mb = pair_mask(db, pb, Tb, "boundary")
        ar = np.mean([parts(Pb, pair_mask(db, pb, Tb, "random", rng))[0] for _ in range(10)])
        diffs.append(ar - parts(Pb, mb)[0])
    d0 = real["random"][0] - real["boundary"][0]
    res["random_minus_boundary"] = [float(d0), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    res["n_long_dialogues"] = int(len(longd))
    print(name, json.dumps(res), flush=True)
    (c.OUT / f"r4_asymmetry_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
