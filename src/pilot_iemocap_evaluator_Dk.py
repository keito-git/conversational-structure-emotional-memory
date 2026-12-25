"""External review 2, 5.3: the same-minus-cross evaluator agreement gap D(k)
for every lag k = 1..KMAX (turn level), separately for same-speaker and
other-speaker pairs. A flat D(k) = evaluator style / speaker impression; a
D(k) that is high at small k and falls = evaluator-specific local temporal
dependence. Also the far plateau (k >= 10) for reference. Dialogue bootstrap.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from iemocap_load import load_iemocap  # noqa: E402
from pilot_iemocap import turn_reduce  # noqa: E402

KMAX = 20
NBOOT = 1000


def sums(d):
    V, spk = turn_reduce(d)
    have = ~np.isnan(V[:, :, 0]); Vz = np.nan_to_num(V)
    E, T, _ = V.shape
    S = np.zeros((KMAX, 2, 2, 2))  # lag, spk(same/other), eval(same/cross), (sum,count)
    for k in range(1, min(KMAX, T - 1) + 1):
        for a in range(T - k):
            b = a + k; sp = 0 if spk[a] == spk[b] else 1
            for e in range(E):
                if not have[e, a]:
                    continue
                for f in range(E):
                    if have[f, b]:
                        ev = 0 if e == f else 1
                        S[k - 1, sp, ev, 0] += Vz[e, a] @ Vz[f, b]; S[k - 1, sp, ev, 1] += 1
    return S


def gap(S):
    t = S.sum(0)
    with np.errstate(invalid="ignore"):
        m = t[..., 0] / t[..., 1]
    return m[:, :, 0] - m[:, :, 1]  # [KMAX, spk]


rng = np.random.default_rng(20261223)
ds = load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger")
res = {}
for kind in ("impro", "script"):
    S = np.array([sums(d) for d in ds if d["kind"] == kind])
    g = gap(S)
    bs = np.array([gap(S[rng.integers(0, len(S), len(S))]) for _ in range(NBOOT)])
    lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
    print(f"== {kind} (dialogs={len(S)})  D(k) = same - cross evaluator agreement")
    for k in range(1, KMAX + 1):
        line = f"   k={k:2d}"
        for sp, lab in ((0, "same spk"), (1, "other spk")):
            if np.isfinite(g[k - 1, sp]):
                line += f"  {lab}: {g[k-1,sp]:+.3f} [{lo[k-1,sp]:+.3f},{hi[k-1,sp]:+.3f}]"
        print(line)
    res[kind] = dict(D=g.tolist(), lo=lo.tolist(), hi=hi.tolist())
Path(__file__).resolve().parent.parent.joinpath("results", "pilot_iemocap_evaluator_Dk.json").write_text(json.dumps(res, indent=1))
