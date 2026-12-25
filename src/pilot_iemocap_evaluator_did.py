"""Internal review R2-W1: is the same-evaluator persistence excess just
evaluator style (each evaluator's habitual label use)?

Agreement a(e,s; f,t) = v_{e,s} . v_{f,t} (probability the two answers
match). Within each dialogue (turn level), average it over pairs of turns at
distance class L (lag 1, lag 2, far = >= FAR turns) for same evaluator (e=f)
and different evaluators (e!=f).
Style bias is the same at every distance, so the difference-in-differences
  DiD_L = [same(L) - cross(L)] - [same(far) - cross(far)]
removes it (and removes dialogue composition). The far class is split by
speaker match so that lag 1 (other speaker) is compared with far
cross-speaker pairs and lag 2 (same speaker) with far same-speaker pairs; this
also removes an evaluator's speaker-specific impression. DiD_L > 0 means label
carry-over between nearby turns beyond style.
Dialogue bootstrap; improvised / scripted.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from iemocap_load import load_iemocap  # noqa: E402
from pilot_iemocap import turn_reduce  # noqa: E402

FAR = 5
CLASSES = ("lag1", "lag2", "far_samespk", "far_crossspk")


def dialog_sums(d):
    V, spk = turn_reduce(d)
    have = ~np.isnan(V[:, :, 0])
    Vz = np.nan_to_num(V)
    E, T, _ = V.shape
    s = {(c, t): [0.0, 0] for c in CLASSES for t in ("same", "cross")}
    for a in range(T):
        for b in range(a + 1, T):
            dist = b - a
            if dist == 1:
                c = "lag1"
            elif dist == 2:
                c = "lag2"
            elif dist >= FAR:
                c = "far_samespk" if spk[a] == spk[b] else "far_crossspk"
            else:
                c = None
            if c is None:
                continue
            for e in range(E):
                if not have[e, a]:
                    continue
                for f in range(E):
                    if not have[f, b]:
                        continue
                    val = float(Vz[e, a] @ Vz[f, b])
                    k = (c, "same" if e == f else "cross")
                    s[k][0] += val
                    s[k][1] += 1
    return s


def summarize(rows, w):
    tot = {k: [0.0, 0.0] for k in rows[0]}
    for wi, r in zip(w, rows):
        if wi == 0:
            continue
        for k, (v, n) in r.items():
            tot[k][0] += wi * v
            tot[k][1] += wi * n
    m = {k: v / n for k, (v, n) in tot.items()}
    gap = {c: m[(c, "same")] - m[(c, "cross")] for c in CLASSES}
    # turn level in dyads: lag 1 = other speaker, lag 2 = same speaker
    return dict(gap_lag1=gap["lag1"], gap_lag2=gap["lag2"], gap_far_cross=gap["far_crossspk"],
                gap_far_same=gap["far_samespk"],
                did_lag1=gap["lag1"] - gap["far_crossspk"], did_lag2=gap["lag2"] - gap["far_samespk"])


def main(root):
    ds = load_iemocap(Path(root), "anger")
    rows = [(d["kind"], dialog_sums(d)) for d in ds]
    out = {}
    rng = np.random.default_rng(20261222)
    for kind in ("all", "impro", "script"):
        sub = [r for k, r in rows if kind == "all" or k == kind]
        D = len(sub)
        pt = summarize(sub, np.ones(D))
        bs = [summarize(sub, rng.multinomial(D, np.ones(D) / D)) for _ in range(1000)]
        ci = {k: [float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))] for k in pt}
        out[kind] = dict(point=pt, ci95=ci, n_dialogs=D)
        print(f"== {kind} (dialogs={D})")
        for k, v in pt.items():
            print(f"   {k:9s} {v:+.4f} [{ci[k][0]:+.4f}, {ci[k][1]:+.4f}]")
    Path(__file__).resolve().parent.parent.joinpath("results", "pilot_iemocap_evaluator_did.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
