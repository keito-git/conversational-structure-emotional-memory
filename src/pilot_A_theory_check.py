"""Theory check for paper A (external review 2, item 3).

Model without memory: Y_t = mu_{D,S_t} + eps_t, eps independent, mean 0.
Then for k >= 1 the (trace) autocovariance is
  C(k) = Var_between_dialog + P_same(k) * Var_within_dialog_between_speaker
         + (1 - P_same(k)) * Cov_other_speaker
i.e. C(k) is an affine function of P_same(k), the probability that turn t+k
is by the same speaker as turn t. Predictions:
 (P1) the acf zigzags in dyads (even lags = same speaker),
 (P2) conditioned on speaker match, C(k | same) and C(k | other) are flat in k,
 (P3) across lags, acf(k) is linear in P_same(k) with no extra decay.
Departures from (P2) measure true temporal structure: decay of C(k | same)
= self-persistence / drift; excess of C(1 | other) = partner coupling.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl

KMAX = 10
for nm in sys.argv[1:]:
    T, S = [], []
    for c, spk, keep in tl.base.load(f"{nm}__turnfirst"):
        T.append(c / np.maximum(c.sum(1, keepdims=True), 1)); S.append(np.asarray(spk))
    mt = np.concatenate(T).mean(0)
    var = np.mean([((x - mt) ** 2).sum(1).mean() for x in T for _ in [0]])
    var = ((np.concatenate(T) - mt) ** 2).sum(1).mean()
    print(f"== {nm}")
    rows = []
    for k in range(1, KMAX + 1):
        acc = {True: [0.0, 0], False: [0.0, 0]}
        for x, s in zip(T, S):
            if len(x) <= k:
                continue
            prod = ((x[:-k] - mt) * (x[k:] - mt)).sum(1)
            same = s[:-k] == s[k:]
            for flag in (True, False):
                acc[flag][0] += prod[same == flag].sum(); acc[flag][1] += (same == flag).sum()
        n = acc[True][1] + acc[False][1]
        ps = acc[True][1] / n
        a_all = (acc[True][0] + acc[False][0]) / n / var
        a_s = acc[True][0] / max(acc[True][1], 1) / var if acc[True][1] > 50 else np.nan
        a_o = acc[False][0] / max(acc[False][1], 1) / var if acc[False][1] > 50 else np.nan
        rows.append((k, ps, a_all, a_s, a_o))
        print(f"   k={k:2d} P_same={ps:.2f} acf={a_all:+.3f} acf|same={a_s:+.3f} acf|other={a_o:+.3f}")
    R = np.array(rows)
    ok = ~np.isnan(R[:, 2])
    b = np.polyfit(R[ok, 1], R[ok, 2], 1)
    pred = np.polyval(b, R[ok, 1])
    r2 = 1 - ((R[ok, 2] - pred) ** 2).sum() / ((R[ok, 2] - R[ok, 2].mean()) ** 2).sum()
    print(f"   acf(k) ~ a + b*P_same(k): a={b[1]:+.3f} b={b[0]:+.3f} R2={r2:.3f}")
