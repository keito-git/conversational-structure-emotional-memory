"""Second multi-party corpus for paper A: EmoryNLP (Friends scenes, 7 Feeling
Wheel emotions, one annotator label per utterance; the stored p_dist is a
smoothed hard label, so we use one-hot hard labels). Scene = dialogue,
first listed speaker = speaker. Runs pilot_C_next_speaker (two turns ago vs
next speaker's own state) and pilot_A_decomp_model_v2 (components)."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl

P = str(Path(os.environ.get("EMO_DATA", Path(__file__).resolve().parent.parent / "data")) / "emorynlp_softlabels.parquet")


def load_emory(name):
    df = pd.read_parquet(P)
    out = []
    for sc, g in df.groupby("scene_id", sort=True):
        g = g.sort_values("utterance_id")
        lab = np.stack(g["p_dist"].values).argmax(1)
        c = np.eye(7)[lab]
        spk = np.array([s[0] if len(s) else "?" for s in g["speakers"].values])
        c, spk = c, spk
        if "__turn" in name:  # first utterance of each speaker run
            first = np.r_[True, spk[1:] != spk[:-1]]
            c, spk = c[first], spk[first]
        out.append((c, spk, None))
    return out


tl.base.load = load_emory
what = sys.argv[1]
if what == "next":
    import pilot_C_next_speaker as cn
    cn.tl.base.load = load_emory
    cn.run("emorynlp__turnfirst")
else:
    import pilot_A_decomp_model_v2 as v2
    v2.tl.base.load = load_emory
    v2.run("emorynlp")
