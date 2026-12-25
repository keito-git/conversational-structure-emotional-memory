"""Review R1 item 7: whose clock does carry-over follow?

For every pair of turns (a, b) by the SAME speaker in a dialogue, record the
conversation gap g = b - a (turns) and the speaker's own gap m (number of own
turns from a to b; m = 1 means b is the speaker's next turn after a).
Pair excess = (z_a . z_b - E_W1[z_a . z_b]) / var, with the exact W1 expectation
(leave-pair-out speaker inner product). If carry-over follows the conversation
clock, the excess depends on g but not on m at fixed g. If it follows the
speaker's own clock, the excess at fixed g is larger for m = 1 than for m >= 2.
If persistence only reflects a stable state, the excess is ~0 everywhere
(the W1 expectation already contains the state).
Also reported: excess of the speaker's last own turn (m = 1), second last (m = 2)
and a random earlier own turn (m >= 3), over all gaps.
95% intervals: dialogue bootstrap.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c
from r1_excess_and_short import expected_matrix

NBOOT = 1000
GB = [1, 2, 3, 4, 5, 6, 8, 11, 16, 1000]  # gap bins [GB[i], GB[i+1])


def pairs(d):
    allx = np.concatenate([p for p, _ in d]); mt = allx.mean(0); var = ((allx - mt) ** 2).sum(1).mean()
    rows = []
    for di, (p, s) in enumerate(d):
        z = p - mt; _, inv = np.unique(s, return_inverse=True)
        E, _ = expected_matrix(z, inv, inv.max() + 1)
        for i in range(inv.max() + 1):
            idx = np.flatnonzero(inv == i)
            for x in range(len(idx)):
                for y in range(x + 1, len(idx)):
                    a, b = idx[x], idx[y]
                    rows.append((di, b - a, y - x, ((z[a] * z[b]).sum() - E[i, i]) / var))
    return np.array(rows)


def cell_means(R, nd):
    """table [gap bin, m in {1, 2, >=3}] of mean excess, and counts."""
    gb = np.searchsorted(GB, R[:, 1], side="right") - 1
    mm = np.minimum(R[:, 2], 3).astype(int) - 1
    S = np.zeros((len(GB) - 1, 3)); N = np.zeros_like(S)
    np.add.at(S, (gb, mm), R[:, 3]); np.add.at(N, (gb, mm), 1)
    return S, N


def run(name):
    d = c.load_turn(name)
    R = pairs(d)
    nd = len(d)
    # per-dialogue sums for the bootstrap
    gb = np.searchsorted(GB, R[:, 1], side="right") - 1; mm = np.minimum(R[:, 2], 3).astype(int) - 1
    PS = np.zeros((nd, len(GB) - 1, 3)); PN = np.zeros_like(PS)
    np.add.at(PS, (R[:, 0].astype(int), gb, mm), R[:, 3]); np.add.at(PN, (R[:, 0].astype(int), gb, mm), 1)
    MS = np.zeros((nd, 3)); MN = np.zeros_like(MS)
    np.add.at(MS, (R[:, 0].astype(int), mm), R[:, 3]); np.add.at(MN, (R[:, 0].astype(int), mm), 1)
    rng = np.random.default_rng(20261225)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = PS.sum(0) / PN.sum(0); mest = MS.sum(0) / MN.sum(0)
        B = []; MB = []
        for _ in range(NBOOT):
            ii = rng.integers(0, nd, nd)
            B.append(PS[ii].sum(0) / PN[ii].sum(0)); MB.append(MS[ii].sum(0) / MN[ii].sum(0))
    lo, hi = np.nanpercentile(B, 2.5, 0), np.nanpercentile(B, 97.5, 0)
    mlo, mhi = np.nanpercentile(MB, 2.5, 0), np.nanpercentile(MB, 97.5, 0)
    # paired contrast m=1 minus m=2 at the same gap bin, pooled over bins weighted by the m=2 count
    def contrast(PSx, PNx):
        with np.errstate(invalid="ignore", divide="ignore"):
            e = PSx.sum(0) / PNx.sum(0)
        w = PNx.sum(0)[:, 1] * (PNx.sum(0)[:, 0] > 30) * (PNx.sum(0)[:, 1] > 30)
        return float(np.nansum((e[:, 0] - e[:, 1]) * w) / w.sum()) if w.sum() else np.nan
    con = contrast(PS, PN)
    cb = [contrast(PS[ii], PN[ii]) for ii in (rng.integers(0, nd, nd) for _ in range(NBOOT))]
    out = dict(gap_bins=GB, excess=est.tolist(), lo=lo.tolist(), hi=hi.tolist(), n=PN.sum(0).tolist(),
               by_m=mest.tolist(), by_m_lo=mlo.tolist(), by_m_hi=mhi.tolist(), n_by_m=MN.sum(0).tolist(),
               contrast_m1_minus_m2_same_gap=[con, float(np.nanpercentile(cb, 2.5)), float(np.nanpercentile(cb, 97.5))])
    print(f"== {name}: own last {mest[0]:+.4f}[{mlo[0]:+.4f},{mhi[0]:+.4f}] second {mest[1]:+.4f}[{mlo[1]:+.4f},{mhi[1]:+.4f}] earlier {mest[2]:+.4f}[{mlo[2]:+.4f},{mhi[2]:+.4f}] | m1-m2 at same gap {con:+.4f} [{out['contrast_m1_minus_m2_same_gap'][1]:+.4f},{out['contrast_m1_minus_m2_same_gap'][2]:+.4f}]")
    N = PN.sum(0)
    for b in range(len(GB) - 1):
        cells = " ".join(f"m{j+1 if j<2 else '3+'}={est[b,j]:+.3f}({int(N[b,j])})" for j in range(3) if N[b, j] > 30)
        if cells:
            print(f"   gap [{GB[b]},{GB[b+1]}): {cells}")
    (c.OUT / f"r1_time_axes_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for nm in (sys.argv[1:] or c.CORPORA):
        run(nm)
