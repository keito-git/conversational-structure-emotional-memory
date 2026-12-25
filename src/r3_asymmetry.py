"""Review round 3, Major comment 5: direction of transitions with 10,000 permutations,
and boundary removal vs. random removal of the same number of transitions.

Turn level, lag 1. For every dialogue, the adjacent pairs (t, t+1) are indexed
t = 0..T-2. 'all' uses every pair. 'boundary' drops the pairs that touch the first two
or the last two turns (pairs 0, 1, T-3, T-2). Both 'boundary' and 'random' use the dialogues
with T >= 9, so that each drops exactly four pairs per dialogue. 'random' keeps the
boundaries and drops the same number of interior pairs at random (20 repetitions, the
median share reported). Each condition is compared with 10,000 draws of N1 (turns
permuted within the dialogue, then the same pair rule applied). Asymmetry share
a = ||(M - M^T)/2||_F / ||M - m_a m_b^T||_F. Pair-wise directions: two-sided
permutation p-values with (b+1)/(B+1), Benjamini-Hochberg at 0.05 over the 21 pairs.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c

K = 7
B = 10000
SEED = 20261227
EMO = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
IU = np.triu_indices(K, 1)


def prep(D):
    P = np.concatenate([p for p, _ in D]); did = np.concatenate([np.full(len(p), i) for i, (p, _) in enumerate(D)])
    pos = np.concatenate([np.arange(len(p)) for p, _ in D]); T = np.concatenate([np.full(len(p), len(p)) for p, _ in D])
    return P, did, pos, T


def mats(P, keep):
    """keep: boolean mask over pair start indices (len(P)-1), True if pair (i, i+1) is used."""
    A = P[:-1][keep]; Bm = P[1:][keep]
    M = A.T @ Bm / len(A); Dv = M - np.outer(A.mean(0), Bm.mean(0))
    As = (M - M.T) / 2
    return np.linalg.norm(As) / np.linalg.norm(Dv), As[IU]


def pair_mask(did, pos, T, rule, rng=None):
    same = did[:-1] == did[1:]
    t = pos[:-1]; TT = T[:-1]
    if rule == "all":
        return same
    ok = same & (TT >= 9)  # at least four interior pairs, so both rules drop exactly four pairs
    if rule == "boundary":
        return ok & (t >= 2) & (t <= TT - 4)
    # random: drop 4 interior pairs (2 <= t <= T-4) per dialogue, keep boundaries
    keep = ok.copy()
    idx = np.flatnonzero(ok & (t >= 2) & (t <= TT - 4))
    r = rng.random(len(idx)); d = did[idx]
    order = np.lexsort((r, d)); idx, d = idx[order], d[order]
    first = np.r_[True, d[1:] != d[:-1]]; rank = np.arange(len(d)) - np.maximum.accumulate(np.where(first, np.arange(len(d)), 0))
    keep[idx[rank < 4]] = False
    return keep


def run(name):
    D = c.load_turn(name); P, did, pos, T = prep(D); rng = np.random.default_rng(SEED)
    masks = {"all": pair_mask(did, pos, T, "all"), "boundary": pair_mask(did, pos, T, "boundary")}
    rand_masks = [pair_mask(did, pos, T, "random", rng) for _ in range(20)]
    real = {k: mats(P, m) for k, m in masks.items()}
    real_rand = [mats(P, m) for m in rand_masks]
    null = {k: [] for k in ("all", "boundary", "random")}; nulpair = {k: [] for k in ("all", "boundary")}
    for b in range(B):
        order = np.lexsort((rng.random(len(P)), did)); Pp = P[order]
        for k in ("all", "boundary"):
            a, v = mats(Pp, masks[k]); null[k].append(a); nulpair[k].append(v)
        null["random"].append(mats(Pp, rand_masks[b % 20])[0])
    res = {}
    for k in ("all", "boundary", "random"):
        nl = np.array(null[k])
        if k == "random":
            a = float(np.median([x[0] for x in real_rand])); res[k] = dict(a_real=a, a_N1_q95=float(np.quantile(nl, 0.95)), p=float((np.sum(nl >= a) + 1) / (B + 1)), n_pairs=int(rand_masks[0].sum()))
            continue
        a, v = real[k]; npv = np.array(nulpair[k])
        pv = (np.sum(np.abs(npv) >= np.abs(v)[None, :], 0) + 1) / (B + 1)
        o = np.argsort(pv); thr = 0.05 * np.arange(1, 22) / 21; okk = pv[o] <= thr; kk = np.flatnonzero(okk).max() + 1 if okk.any() else 0
        sig = np.zeros(21, bool); sig[o[:kk]] = True
        res[k] = dict(a_real=float(a), a_N1_q95=float(np.quantile(nl, 0.95)), p=float((np.sum(nl >= a) + 1) / (B + 1)), n_pairs=int(masks[k].sum()),
                      min_p=float(pv.min()), n_sig=int(sig.sum()),
                      sig=[(f"{EMO[i]}->{EMO[j]}" if v[q] > 0 else f"{EMO[j]}->{EMO[i]}", float(pv[q])) for q, (i, j) in enumerate(zip(*IU)) if sig[q]])
    print(name, json.dumps(res), flush=True)
    (c.OUT / f"r3_asymmetry_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
