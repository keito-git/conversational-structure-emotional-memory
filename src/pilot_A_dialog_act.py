"""External review 2, 2.1: does partner coupling survive control for dialogue
acts (question -> answer etc.)? DailyDialog-LLM soft labels aligned with the
original DailyDialog dialogue-act annotation (1 inform, 2 question,
3 directive, 4 commissive; train, validation, test order).

Partner coupling at lag 1 (adjacent utterances of different speakers),
normalised by variance, real vs. world W1 (each speaker's utterances shuffled
within the dialogue; acts move with their utterance), for
  raw    : p centred by the global mean
  resid  : p minus the mean emotion of its own act (act-specific means)
  resid2 : p minus the mean emotion of its (previous act, own act) pair
and the excess real - W1 within strata of (act_t, act_t+1).
Dialogue bootstrap for the excesses."""
import os
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(os.environ.get("DAILYDIALOG_RAW", Path(__file__).resolve().parent.parent / "data_dailydialog_raw"))
NW = 100
rng = np.random.default_rng(20261223)
ACT = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}


def load():
    acts, texts = [], []
    for sp in ("train", "validation", "test"):
        acts += [list(map(int, l.split())) for l in open(RAW / f"{sp}/dialogues_act_{sp}.txt")]
        texts += [l.strip().split("__eou__")[0].strip() for l in open(RAW / f"{sp}/dialogues_{sp}.txt")]
    L = pd.read_parquet(Path(os.environ.get("EMO_DATA", Path(__file__).resolve().parent.parent / "data")) / "dailydialog_softlabels_llm.parquet")
    out, bad = [], 0
    for i, (did, g) in enumerate(L.groupby("dialog_id", sort=True)):
        g = g.sort_values("turn_id")
        P = np.stack(g["p_dist"].values)
        if i >= len(acts) or len(acts[i]) != len(P) or texts[i][:20] != g["utterance"].iloc[0].strip()[:20]:
            bad += 1
            continue
        out.append((P, np.array(acts[i]), g["speaker_id"].values))
    return out, bad


def coupling(ds, X):
    num, n = 0.0, 0
    den = np.concatenate(X); var = (den ** 2).sum(1).mean()
    for (P, A, S), x in zip(ds, X):
        m = S[1:] != S[:-1]
        num += (x[:-1][m] * x[1:][m]).sum(); n += m.sum()
    return num / n / var


def w1(ds):
    idx = []
    for P, A, S in ds:
        perm = np.arange(len(P))
        for s in np.unique(S):
            k = np.flatnonzero(S == s); perm[k] = rng.permutation(k)
        idx.append(perm)
    return idx


def main():
    ds, bad = load()
    print(f"aligned dialogues={len(ds)} (unaligned skipped={bad})")
    allP = np.concatenate([d[0] for d in ds]); allA = np.concatenate([d[1] for d in ds])
    mu = allP.mean(0)
    m_act = {a: allP[allA == a].mean(0) for a in ACT}
    prevA = np.concatenate([np.r_[0, d[1][:-1]] for d in ds])
    m_pair = {}
    for pa in range(5):
        for a in ACT:
            sel = (prevA == pa) & (allA == a)
            if sel.sum() > 30:
                m_pair[(pa, a)] = allP[sel].mean(0)
    def series(kind, perm=None):
        X = []
        for di, (P, A, S) in enumerate(ds):
            pr = np.arange(len(P)) if perm is None else perm[di]
            Pp, Ap = P[pr], A[pr]
            if kind == "raw":
                X.append(Pp - mu)
            elif kind == "resid":
                X.append(Pp - np.stack([m_act[a] for a in Ap]))
            else:
                prev = np.r_[0, Ap[:-1]]
                X.append(Pp - np.stack([m_pair.get((pa, a), m_act[a]) for pa, a in zip(prev, Ap)]))
        return X
    res = {}
    perms = [w1(ds) for _ in range(NW)]
    for kind in ("raw", "resid", "resid2"):
        c = coupling(ds, series(kind)); nul = np.mean([coupling(ds, series(kind, p)) for p in perms])
        res[kind] = dict(real=c, w1=nul, excess=c - nul)
    # bootstrap of excess
    D = len(ds)
    boots = {k: [] for k in res}
    for _ in range(200):
        sel = rng.integers(0, D, D)
        sub = [ds[i] for i in sel]
        for kind in res:
            Xr = [series(kind)[i] for i in sel] if False else None
        # recompute on subset with a few W1 worlds
        dsb = sub
        def ser(kind, perm=None):
            X = []
            for di, (P, A, S) in enumerate(dsb):
                pr = np.arange(len(P)) if perm is None else perm[di]
                Pp, Ap = P[pr], A[pr]
                if kind == "raw":
                    X.append(Pp - mu)
                elif kind == "resid":
                    X.append(Pp - np.stack([m_act[a] for a in Ap]))
                else:
                    prev = np.r_[0, Ap[:-1]]
                    X.append(Pp - np.stack([m_pair.get((pa, a), m_act[a]) for pa, a in zip(prev, Ap)]))
            return X
        pp = [w1(dsb) for _ in range(5)]
        for kind in res:
            boots[kind].append(coupling(dsb, ser(kind)) - np.mean([coupling(dsb, ser(kind, p)) for p in pp]))
    for kind, v in res.items():
        lo, hi = np.percentile(boots[kind], [2.5, 97.5])
        v["ci"] = [float(lo), float(hi)]
        print(f"   {kind:6s} partner coupling real={v['real']:+.3f} W1={v['w1']:+.3f} excess={v['excess']:+.3f} [{lo:+.3f},{hi:+.3f}]")
    # stratified by act pair (raw p, centred globally): covariance of adjacent cross-speaker pairs real vs W1
    print("   by act pair (raw, excess of mean cross product over W1, n pairs):")
    strat = {}
    for a1 in ACT:
        for a2 in ACT:
            def cp(perm=None):
                num, n = 0.0, 0
                for di, (P, A, S) in enumerate(ds):
                    pr = np.arange(len(P)) if perm is None else perm[di]
                    x = P[pr] - mu; Ap = A[pr]; Sp = S[pr]
                    m = (Sp[1:] != Sp[:-1]) & (Ap[:-1] == a1) & (Ap[1:] == a2)
                    num += (x[:-1][m] * x[1:][m]).sum(); n += m.sum()
                return (num / n if n else np.nan), n
            r, n = cp()
            if n < 300:
                continue
            nu = np.nanmean([cp(p)[0] for p in perms[:30]])
            strat[f"{ACT[a1]}->{ACT[a2]}"] = dict(n=int(n), real=r, w1=nu)
            print(f"      {ACT[a1]:>10s}->{ACT[a2]:<10s} n={n:6d} real={r:+.4f} W1={nu:+.4f} excess={r-nu:+.4f}")
    res["strata"] = strat
    Path(__file__).resolve().parent.parent.joinpath("results", "pilot_A_dialog_act.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
