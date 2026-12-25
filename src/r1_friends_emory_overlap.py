"""Review R1 item 10.6: Friends (EmotionLines) and EmoryNLP both come from the
TV series Friends. Find EmoryNLP scenes that share dialogue with an EmotionLines
Friends dialogue: a scene overlaps when at least half of its distinctive
utterances (normalised text, >= 15 characters) occur in one EmotionLines dialogue.
Writes the list of overlapping scene ids."""
import json
import re
from collections import Counter, defaultdict

import pandas as pd

import pilot_A_static_vs_temporal as b
import r1_common as c


def norm(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower().replace("\u2019", "'"))


em = pd.read_parquet(c.EMORY)
el = pd.read_parquet(b.DATA / "emotionlines_softlabels_v2_bsetd.parquet")
el = el[el.dataset_source == "friends"]
index = defaultdict(set)
for did, u in zip(el.dialog_id, el.utterance):
    n = norm(u)
    if len(n) >= 15:
        index[n].add(did)
over, nscene, stats = [], 0, []
for sc, g in em.groupby("scene_id"):
    us = [norm(u) for u in g.utterance if len(norm(u)) >= 15]
    nscene += 1
    if not us:
        continue
    hits = Counter(d for u in us for d in index.get(u, ()))
    if hits:
        d, h = hits.most_common(1)[0]
        stats.append(h / len(us))
        if h / len(us) >= 0.5:
            over.append(sc)
print(f"EmoryNLP scenes {nscene}; overlapping with an EmotionLines Friends dialogue: {len(over)} ({len(over)/nscene:.1%})")
(c.OUT / "r1_friends_emory_overlap.json").write_text(json.dumps(dict(n_scenes=nscene, overlap=over), indent=1))
