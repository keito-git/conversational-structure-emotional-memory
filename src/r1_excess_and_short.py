"""Review R1 items 4 and 5.

Item 4 (sum constraint and non-parametric excess). W1 permutes each speaker's
turns within the dialogue, so the sum of z_a.z_b over all pairs of distinct
turns of one speaker is unchanged. Hence sum_k N_s(k) d_s(k) = 0 over all lags,
where d_s(k) is the real minus W1-expected same-speaker covariance. The W1
expectation is computed exactly: for same-speaker pairs the leave-pair-out
inner product, for cross-speaker pairs the product of speaker means.
We report d_s(k), d_o(k) with dialogue-bootstrap 95% intervals (lags 1..16),
the constraint check, the first lag at which d_s turns negative, and how much
of the positive short-lag excess is offset at longer lags.

Item 5 (short dialogues). Per-speaker turn counts, the expected share of turn
slots that W1 actually changes (1 - 1/n_i per speaker), the share of real
adjacent turn pairs preserved in W1 (simulated), and the W1 shares of the
partner lag-1 and own-turn lag-2 correlations when only dialogues in which every
speaker has at least m turns are kept (m = 1, 3, 5, 10).
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c

KMAX = 16
NBOOT = 500
rng = np.random.default_rng(20261225)


def expected_matrix(z, inv, ns):
    S = np.stack([z[inv == i].sum(0) for i in range(ns)])
    Q = np.array([(z[inv == i] ** 2).sum() for i in range(ns)])
    cnt = np.bincount(inv, minlength=ns).astype(float)
    mean = S / cnt[:, None]
    E = mean @ mean.T
    np.fill_diagonal(E, np.where(cnt > 1, ((S ** 2).sum(1) - Q) / np.maximum(cnt * (cnt - 1), 1), 0.0))
    return E, cnt


def per_dialog(dialogs, mt, kmax):
    """[n_dialog, kmax, 2 (same, other), 3 (real sum, W1-expected sum, count)]"""
    A = np.zeros((len(dialogs), kmax, 2, 3))
    for i, (p, s) in enumerate(dialogs):
        z = p - mt
        _, inv = np.unique(s, return_inverse=True)
        E, _ = expected_matrix(z, inv, inv.max() + 1)
        for k in range(1, min(kmax, len(p) - 1) + 1):
            pr = (z[:-k] * z[k:]).sum(1); e = E[inv[:-k], inv[k:]]; same = inv[:-k] == inv[k:]
            for j, m in enumerate((same, ~same)):
                A[i, k - 1, j] = pr[m].sum(), e[m].sum(), m.sum()
    return A


def excess(A, var):
    t = A.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (t[..., 0] - t[..., 1]) / t[..., 2] / var, t[..., 0] / t[..., 2] / var, t[..., 1] / t[..., 2] / var


def run(name):
    d = c.load_turn(name)
    allx = np.concatenate([p for p, _ in d]); mt = allx.mean(0); var = ((allx - mt) ** 2).sum(1).mean()
    Lmax = max(len(p) for p, _ in d)
    Afull = per_dialog(d, mt, Lmax - 1)
    tot = Afull.sum(0)
    constraint = float((tot[:, 0, 0] - tot[:, 0, 1]).sum() / var)  # should be ~0
    pos_mass = float(np.clip(tot[:, 0, 0] - tot[:, 0, 1], 0, None).sum() / var)
    A = Afull[:, :KMAX]
    dex, r, h = excess(A, var)
    boots = np.array([excess(A[rng.integers(0, len(d), len(d))], var)[0] for _ in range(NBOOT)])
    lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
    n = A.sum(0)[..., 2]
    ks = int(np.flatnonzero(n[:, 0] > 30)[0]) + 1
    neg = [k + 1 for k in range(ks, KMAX) if n[k, 0] > 30 and hi[k, 0] < 0]
    first_neg = next((k + 1 for k in range(ks - 1, KMAX) if n[k, 0] > 30 and dex[k, 0] < 0), None)
    # short dialogues
    cnts = np.concatenate([np.unique(s, return_counts=True)[1] for _, s in d])
    moved = float(np.sum(cnts * (1 - 1 / cnts)) / cnts.sum())
    preserved = []
    for _ in range(20):
        keep = tot_pairs = 0
        for p, s in d:
            _, inv = np.unique(s, return_inverse=True)
            src = np.arange(len(s))
            for i in range(inv.max() + 1):
                idx = np.flatnonzero(inv == i); src[idx] = idx[rng.permutation(len(idx))]
            keep += np.sum(src[1:] - src[:-1] == 1); tot_pairs += len(s) - 1
        preserved.append(keep / tot_pairs)
    sub = {}
    for m in (1, 3, 5, 10):
        keepi = [i for i, (p, s) in enumerate(d) if np.unique(s, return_counts=True)[1].min() >= m]
        if len(keepi) < 20:
            sub[m] = dict(n_dialogs=len(keepi)); continue
        Asub = A[keepi]
        _, rr, hh = excess(Asub, var)
        sub[m] = dict(n_dialogs=len(keepi), share_partner1=float(hh[0, 1] / rr[0, 1]),
                      share_own2=float(hh[1, 0] / rr[1, 0]) if np.isfinite(rr[1, 0]) else None)
    out = dict(d_same=dex[:, 0].tolist(), d_other=dex[:, 1].tolist(), lo_same=lo[:, 0].tolist(), hi_same=hi[:, 0].tolist(),
               lo_other=lo[:, 1].tolist(), hi_other=hi[:, 1].tolist(), r_same=r[:, 0].tolist(), r_other=r[:, 1].tolist(),
               h_same=h[:, 0].tolist(), h_other=h[:, 1].tolist(), n_same=n[:, 0].tolist(), n_other=n[:, 1].tolist(),
               first_same_lag=ks, constraint_sum=constraint, positive_mass=pos_mass, first_negative_lag=first_neg,
               significantly_negative_lags=neg, turns_per_speaker_median=float(np.median(cnts)),
               share_speakers_1turn=float((cnts == 1).mean()), share_speakers_ge5=float((cnts >= 5).mean()),
               w1_moved_share=moved, w1_adjacent_preserved=float(np.mean(preserved)), subsets=sub)
    print(f"== {name}: constraint={constraint:+.2e} (positive mass {pos_mass:.1f}) first_same_lag={ks} "
          f"d_s={dex[ks-1,0]:+.3f}[{lo[ks-1,0]:+.3f},{hi[ks-1,0]:+.3f}] d_o1={dex[0,1]:+.3f}[{lo[0,1]:+.3f},{hi[0,1]:+.3f}] "
          f"first_neg={first_neg} sig_neg={neg}")
    print(f"   turns/speaker median={np.median(cnts):.0f} 1turn={out['share_speakers_1turn']:.2f} >=5={out['share_speakers_ge5']:.2f} "
          f"W1 moved={moved:.2f} adjacent kept={out['w1_adjacent_preserved']:.3f} subsets={sub}", flush=True)
    (c.OUT / f"r1_excess_short_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for nm in (sys.argv[1:] or c.CORPORA):
        run(nm)
