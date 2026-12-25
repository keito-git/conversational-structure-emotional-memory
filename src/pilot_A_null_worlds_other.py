"""Out-of-sample null world for paper A (replaces the first-half/second-half
attempt in 21, which reused turns in short dialogues).

W_other: keep the real speaker schedule of a dialogue; fill every turn slot of
speaker s with a turn (whole speaker run) of the same person s drawn without
replacement from s's turns in OTHER dialogues. The speaker distribution is
therefore never estimated from the dialogue being reproduced, and pools are
large (no reuse). It keeps the person's trait-level distribution but drops
any dialogue-specific state. Compared with W1 (in-dialogue shuffle) on the
same dialogues, the gap W1 - W_other measures dialogue-specific speaker state.
Only dialogues in which every speaker appears in >= MIN_DLG dialogues are used.
Corpora with persistent speaker identities: EmotionLines-Friends, EmotionPush,
IEMOCAP (speaker = session + actor gender).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_null_worlds as nw  # noqa: E402

MIN_DLG = 5
NW = 200
OUT = Path(__file__).resolve().parent.parent / "results"


def dialogs_with_ids(name):
    if name.startswith("iemocap"):
        from iemocap_load import load_iemocap
        kind = name.split("_")[1]
        out = []
        for d in load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger"):
            if d["kind"] != kind:
                continue
            ok = ~np.all(np.isnan(d["V"][:, :, 0]), axis=0)
            p = np.nanmean(d["V"][:, ok], axis=0)
            out.append((p, np.array([d["session"] + s for s in d["spk"][ok]])))
        return out
    return nw.load_dialogs(name)


def run(name):
    ds = dialogs_with_ids(name)
    # filter until stable: after dropping dialogues, a speaker may fall below
    # MIN_DLG remaining dialogues (v1 looped forever on such speakers)
    while True:
        cnt = {}
        for _, spk in ds:
            for s in set(spk):
                cnt[s] = cnt.get(s, 0) + 1
        keep = [(p, spk) for p, spk in ds if all(cnt[s] >= MIN_DLG for s in set(spk))]
        if len(keep) == len(ds):
            break
        ds = keep
    tls = [nw.turns(p, spk) for p, spk in ds]
    pool = {}
    for di, tl in enumerate(tls):
        for s, b in tl:
            pool.setdefault(s, []).append((di, b))
    rng = np.random.default_rng(20261223)

    def w_other():
        order = {s: list(rng.permutation(len(v))) for s, v in pool.items()}
        out = []
        for di, tl in enumerate(tls):
            row = []
            for s, _ in tl:
                while True:
                    if not order[s]:
                        order[s] = list(rng.permutation(len(pool[s])))
                    j = order[s].pop()
                    if pool[s][j][0] != di:
                        break
                row.append((s, pool[s][j][1]))
            out.append(row)
        return out

    real = nw.metrics(tls)
    keys = list(nw.CELLS) + ["sync", "markov_gain"]
    res = {"n_dialogs": len(tls), "real": {k: real[k] for k in keys}, "real_acf": real["acf"]}
    print(f"== {name}: dialogs with recurring speakers = {len(tls)}")
    for wname, gen in (("W1", lambda: nw.make_world(ds, "W1", rng)), ("W_other", w_other)):
        ms = [nw.metrics(gen()) for _ in range(NW)]
        s = {k: [float(np.mean([m[k] for m in ms])), float(np.percentile([m[k] for m in ms], 2.5)), float(np.percentile([m[k] for m in ms], 97.5))] for k in keys}
        lc = np.array([np.corrcoef(m["lift_off"], real["lift_off"])[0, 1] for m in ms])
        s["lift_corr"] = [float(lc.mean()), float(np.percentile(lc, 2.5)), float(np.percentile(lc, 97.5))]
        acf = np.array([m["acf"] for m in ms])
        s["acf"] = np.nanmean(acf, 0).tolist()
        res[wname] = s
        print(f"   [{wname}] lift_corr={s['lift_corr'][0]:.3f} [{s['lift_corr'][1]:.3f},{s['lift_corr'][2]:.3f}]  sync={s['sync'][0]:.3f} (real {real['sync']:.3f})  markov_gain={s['markov_gain'][0]:+.3f} (real {real['markov_gain']:+.3f})")
        print(f"      acf1-8 world={np.round(np.nanmean(acf,0)[:8],3).tolist()}")
    print(f"      acf1-8 real ={np.round(real['acf'][:8],3).tolist()}")
    (OUT / f"pilot_A_null_worlds_other_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
