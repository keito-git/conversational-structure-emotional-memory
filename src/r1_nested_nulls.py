"""Review R1 items 2 and 6: nested null models and effect-size reproduction.

Worlds (speaker slots and dialogue lengths always kept; turns move as blocks):
  N0 corpus     : turn blocks permuted over all slots of the corpus
  N1 dialogue   : turn blocks permuted within the dialogue, ignoring speakers
  N2 = W1       : turn blocks permuted within each speaker of the dialogue
  N3 = W2       : each speaker's own turn sequence circularly rotated
  real
Metrics: lift of the 42 off-diagonal transitions (utterance level), its
reproduction (correlation, regression slope of null on real, MAE, sign
agreement, top-10 overlap by |lift|, correlation weighted by real frequency),
turn-level acf at lags 1..16, the partner lag-1 and own-turn lag-2
correlations, and the 2nd-order Markov gain.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import r1_common as c
from pilot_A_null_worlds import K, OFF, markov_gain, turns

NW = 100
KMAX = 16
SEED = 20261225


def world(dialogs, kind, rng):
    TL = [turns(p, s) for p, s in dialogs]
    if kind == "real":
        return TL
    if kind == "N0":
        blocks = [b for tl in TL for _, b in tl]
        perm = rng.permutation(len(blocks)); out = []; i = 0
        for tl in TL:
            out.append([(s, blocks[perm[i + j]]) for j, (s, _) in enumerate(tl)]); i += len(tl)
        return out
    out = []
    for tl in TL:
        if kind == "N1":
            perm = rng.permutation(len(tl))
            out.append([(s, tl[j][1]) for (s, _), j in zip(tl, perm)]); continue
        by = {}
        for i, (s, _) in enumerate(tl):
            by.setdefault(s, []).append(i)
        new = list(tl)
        for s, idx in by.items():
            if kind == "W1":
                order = rng.permutation(len(idx))
            else:
                order = np.roll(np.arange(len(idx)), rng.integers(len(idx)) if len(idx) > 1 else 0)
            for slot, j in zip(idx, order):
                new[slot] = (s, tl[idx[j]][1])
        out.append(new)
    return out


def metrics(W):
    A, B, allp = [], [], []
    for tl in W:
        P = np.concatenate([b for _, b in tl]); allp.append(P)
        if len(P) > 1:
            A.append(P[:-1]); B.append(P[1:])
    A, B = np.concatenate(A), np.concatenate(B)
    M = A.T @ B / len(A); mu = np.concatenate(allp).mean(0)
    lift = np.log2(np.maximum(M, 1e-12) / np.outer(mu, mu))
    T = [np.array([b[0] for _, b in tl]) for tl in W]
    S = [np.array([s for s, _ in tl]) for tl in W]
    Pt = np.concatenate(T); mt = Pt.mean(0); var = ((Pt - mt) ** 2).sum(1).mean()
    acf = []; so = [0.0, 0]; ss = [0.0, 0]
    for k in range(1, KMAX + 1):
        num = n = 0
        for x, s in zip(T, S):
            if len(x) > k:
                pr = ((x[:-k] - mt) * (x[k:] - mt)).sum(1); num += pr.sum(); n += len(pr)
                if k == 1:
                    m = s[:-1] != s[1:]; so[0] += pr[m].sum(); so[1] += m.sum()
                if k == 2:
                    m = s[:-2] == s[2:]; ss[0] += pr[m].sum(); ss[1] += m.sum()
        acf.append(num / n / var if n else np.nan)
    return dict(lift=lift[OFF], M=M[OFF], acf=np.array(acf), partner1=so[0] / so[1] / var,
                own2=ss[0] / max(ss[1], 1) / var, markov_gain=markov_gain([x.argmax(1) for x in T]))


def repro(null, real):
    x, y = real["lift"], null["lift"]
    w = real["M"] / real["M"].sum()
    mx, my = (w * x).sum(), (w * y).sum()
    wcorr = (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())
    top_r = set(np.argsort(-np.abs(x))[:10]); top_n = set(np.argsort(-np.abs(y))[:10])
    return dict(corr=np.corrcoef(x, y)[0, 1], slope=np.polyfit(x, y, 1)[0], mae=np.abs(x - y).mean(),
                rmse=np.sqrt(((x - y) ** 2).mean()), sign=(np.sign(x) == np.sign(y)).mean(),
                top10=len(top_r & top_n) / 10, wcorr=wcorr)


def summ(v):
    v = np.asarray(v, float)
    return [float(np.nanmean(v)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def run(name):
    d = c.load_utt(name)
    rng = np.random.default_rng(SEED)
    real = metrics(world(d, "real", rng))
    out = {"real": {k: (v.tolist() if hasattr(v, "tolist") else float(v)) for k, v in real.items() if k not in ("M",)}}
    print(f"== {name}  real partner1={real['partner1']:.3f} own2={real['own2']:.3f} markov={real['markov_gain']:.4f}")
    for kind in ("N0", "N1", "W1", "W2"):
        ms = [metrics(world(d, kind, rng)) for _ in range(NW)]
        rp = [repro(m, real) for m in ms]
        o = {k: summ([r[k] for r in rp]) for k in rp[0]}
        for k in ("partner1", "own2", "markov_gain"):
            o[k] = summ([m[k] for m in ms])
        acf = np.array([m["acf"] for m in ms])
        o["acf_mean"] = acf.mean(0).tolist(); o["acf_lo"] = np.percentile(acf, 2.5, 0).tolist(); o["acf_hi"] = np.percentile(acf, 97.5, 0).tolist()
        o["share_partner1"] = o["partner1"][0] / real["partner1"]; o["share_own2"] = o["own2"][0] / real["own2"]
        o["share_markov"] = o["markov_gain"][0] / real["markov_gain"]
        out[kind] = o
        print(f"   {kind}: corr={o['corr'][0]:.3f} slope={o['slope'][0]:.2f} mae={o['mae'][0]:.3f} sign={o['sign'][0]:.2f} top10={o['top10'][0]:.2f} wcorr={o['wcorr'][0]:.3f} | partner1 {o['share_partner1']:.2f} own2 {o['share_own2']:.2f} markov {o['share_markov']:.2f}", flush=True)
    (c.OUT / f"r1_nested_nulls_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for nm in (sys.argv[1:] or c.CORPORA):
        run(nm)
