"""Review R1 item 9: evaluator dependence in IEMOCAP, as a result section.

Four agreement curves M(k) by lag k (turn level): same/different speaker x
same/different evaluator, where agreement = inner product of two evaluators'
label vectors. Then the gap D(k) = M(same evaluator) - M(different evaluator)
under three centrings of each evaluator's vectors:
  raw            : no centring
  pref           : minus the evaluator's mean label vector in the dialogue
                   (removes a stable label preference of that evaluator)
  pref+speaker   : minus the evaluator's mean vector for that speaker in the
                   dialogue (also removes a stable impression of the speaker)
A gap that survives pref+speaker centring and falls with k points to a local
dependence between an evaluator's successive judgments. A gap that vanishes
after centring points to stable preferences or impressions.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from iemocap_load import load_iemocap  # noqa: E402
from pilot_iemocap import turn_reduce  # noqa: E402

KMAX = 16
NBOOT = 1000


def sums(d, mode):
    V, spk = turn_reduce(d)
    have = ~np.isnan(V[:, :, 0]); Vz = np.nan_to_num(V).copy()
    E, T, _ = V.shape
    if mode != "raw":
        for e in range(E):
            groups = [np.ones(T, bool)] if mode == "pref" else [spk == s for s in np.unique(spk)]
            for g in groups:
                m = g & have[e]
                if m.sum() > 1:
                    Vz[e, m] -= Vz[e, m].mean(0)
                elif m.sum() == 1:
                    have[e, m] = False
    S = np.zeros((KMAX, 2, 2, 2))
    for k in range(1, min(KMAX, T - 1) + 1):
        a = np.arange(T - k); b = a + k; sp = (spk[a] != spk[b]).astype(int)
        for e in range(E):
            for f in range(E):
                ok = have[e, a] & have[f, b]
                ip = (Vz[e, a] * Vz[f, b]).sum(1)
                ev = 0 if e == f else 1
                for s in (0, 1):
                    m = ok & (sp == s)
                    S[k - 1, s, ev, 0] += ip[m].sum(); S[k - 1, s, ev, 1] += m.sum()
    return S


def curves(S):
    t = S.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return t[..., 0] / t[..., 1]  # [KMAX, spk, eval]


rng = np.random.default_rng(20261225)
ds = load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger")
res = {}
for kind in ("impro", "script"):
    res[kind] = {}
    for mode in ("raw", "pref", "pref+speaker"):
        S = np.array([sums(d, mode) for d in ds if d["kind"] == kind])
        M = curves(S); D = M[..., 0] - M[..., 1]
        bs = []
        for _ in range(NBOOT):
            Mb = curves(S[rng.integers(0, len(S), len(S))]); bs.append(Mb[..., 0] - Mb[..., 1])
        lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
        res[kind][mode] = dict(M=M.tolist(), D=D.tolist(), lo=lo.tolist(), hi=hi.tolist())
        line = f"{kind:6s} {mode:13s}"
        for k in (1, 2, 3, 4, 6, 10, 14):
            line += f" | k{k}: s {D[k-1,0]:+.3f} o {D[k-1,1]:+.3f}"
        print(line, flush=True)
        if mode == "raw":
            print(f"       M(k=2,same spk): same eval {M[1,0,0]:.3f} diff eval {M[1,0,1]:.3f}; M(k=1, other spk): same eval {M[0,1,0]:.3f} diff eval {M[0,1,1]:.3f}")
Path(__file__).resolve().parent.parent.joinpath("results", "r1_annotator_iemocap.json").write_text(json.dumps(res, indent=1))
