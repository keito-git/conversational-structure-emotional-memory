"""External review 2, item 2: out-of-sample version of the null world W1.

For each dialogue, split its turns (speaker runs) at the middle. The second
half is the evaluation target. World W1-holdout rebuilds the second half on
the real speaker schedule, filling each slot of speaker s with a turn drawn
without replacement (reshuffled when exhausted) from s's FIRST-half turns (the speaker distribution is never
estimated from the turns it has to reproduce). Slots whose speaker did not
speak in the first half are dropped from both real and world. Metrics are the
same as pilot_A_null_worlds.py, computed on second halves only.
A comparison world W1-in shuffles the second half's own turns (in-sample).
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_null_worlds as nw

NW = 200


def halves(dialogs):
    out = []
    for p, spk in dialogs:
        tl = nw.turns(p, spk)
        if len(tl) < 8:
            continue
        h = len(tl) // 2
        first, second = tl[:h], tl[h:]
        pool = {}
        for s, b in first:
            pool.setdefault(s, []).append(b)
        second = [(s, b) for s, b in second if s in pool]
        if len(second) >= 3:
            out.append((pool, second))
    return out


def world(hs, kind, rng):
    out = []
    for pool, second in hs:
        if kind == "real":
            out.append(second)
        elif kind == "holdout":
            # draw WITHOUT replacement from the first-half pool; reshuffle only
            # when a speaker's pool is exhausted (avoids repeated turns that
            # would inflate same-speaker similarity)
            order = {s: list(rng.permutation(len(v))) for s, v in pool.items()}
            row = []
            for s, _ in second:
                if not order[s]:
                    order[s] = list(rng.permutation(len(pool[s])))
                row.append((s, pool[s][order[s].pop()]))
            out.append(row)
        else:  # in-sample shuffle of the second half
            by = {}
            for i, (s, _) in enumerate(second):
                by.setdefault(s, []).append(i)
            new = list(second)
            for s, idx in by.items():
                for slot, j in zip(idx, rng.permutation(idx)):
                    new[slot] = (s, second[j][1])
            out.append(new)
    return out


for name in sys.argv[1:]:
    hs = halves(nw.load_dialogs(name))
    rng = np.random.default_rng(20261223)
    real = nw.metrics(world(hs, "real", rng))
    res = {"real": {k: real[k] for k in list(nw.CELLS) + ["sync", "markov_gain"]}, "n_dialogs": len(hs)}
    print(f"== {name} second halves (dialogs={len(hs)})")
    for kind in ("insample", "holdout"):
        ms = [nw.metrics(world(hs, kind, rng)) for _ in range(NW)]
        lc = np.array([np.corrcoef(m["lift_off"], real["lift_off"])[0, 1] for m in ms])
        summ = {k: [float(np.mean([m[k] for m in ms])), float(np.percentile([m[k] for m in ms], 2.5)),
                    float(np.percentile([m[k] for m in ms], 97.5))] for k in list(nw.CELLS) + ["sync", "markov_gain"]}
        summ["lift_corr"] = [float(lc.mean()), float(np.percentile(lc, 2.5)), float(np.percentile(lc, 97.5))]
        acf = np.array([m["acf"][:6] for m in ms])
        summ["acf1to6"] = acf.mean(0).tolist()
        res[kind] = summ
        print(f"   [{kind}] lift_corr={summ['lift_corr'][0]:.3f} [{summ['lift_corr'][1]:.3f},{summ['lift_corr'][2]:.3f}]"
              + "".join(f" {k}={summ[k][0]:+.3f}(real {real[k]:+.3f})" for k in list(nw.CELLS) + ["sync", "markov_gain"]))
        print(f"      acf1-6 world={np.round(acf.mean(0), 3).tolist()} real={np.round(real['acf'][:6], 3).tolist()}")
    Path(__file__).resolve().parent.parent.joinpath("results", f"pilot_A_null_worlds_holdout_{name}.json").write_text(json.dumps(res, indent=1))
