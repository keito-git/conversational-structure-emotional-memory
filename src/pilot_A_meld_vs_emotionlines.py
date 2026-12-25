"""Pilot A-6: same Friends utterances, text-only labels (EmotionLines, MTurk)
vs audio-visual labels (MELD). Paired test of the speaker-composition residual.

MELD re-annotated EmotionLines' Friends dialogues with audio and video.
We align MELD utterances to EmotionLines utterances (speaker + normalized
text inside one aligned dialogue), reduce to turns (first utterance of each
speaker run), and compute the residual rho_E of pilot_A_speaker_null.py for
three label versions on exactly the same sequences:
  meld_hard: MELD label (one-hot)
  el_hard:   EmotionLines majority label (one-hot)
  el_soft:   EmotionLines vote distribution
Projection reference C0 = EmotionLines cross-annotator static covariance on
the aligned utterances (common to all versions). Paired dialog bootstrap gives
the CI of the difference el_hard - meld_hard.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_speaker_null as sn  # noqa: E402
from pilot_A_static_vs_temporal import DATA, EMO, K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NBOOT = 2000
SEED = 20261222


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def align():
    el = pd.read_parquet(DATA / "emotionlines_softlabels_v2_bsetd.parquet")
    el = el[el.dataset_source == "friends"].sort_values(["dialog_id", "turn_id"]).reset_index(drop=True)
    el["key"] = el.speaker_raw.str.lower().str.strip() + "|" + el.utterance.map(norm)
    me = pd.read_parquet(DATA / "meld_softlabels_real.parquet")
    me = me.sort_values(["split", "Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)
    me["key"] = me.Speaker.str.lower().str.strip() + "|" + me.Utterance.map(norm)
    # unique, informative keys for dialogue alignment
    el_cnt = Counter(el.key)
    key2dlg = {k: d for k, d in zip(el.key, el.dialog_id) if el_cnt[k] == 1 and len(k.split("|")[1]) >= 12}
    el_by_dlg = {d: g for d, g in el.groupby("dialog_id")}
    seqs, stats = [], Counter()
    for (sp, did), g in me.groupby(["split", "Dialogue_ID"]):
        cands = [key2dlg[k] for k in g.key if k in key2dlg]
        stats["meld_dialogs"] += 1
        if not cands:
            continue
        dlg, nvote = Counter(cands).most_common(1)[0]
        eg = el_by_dlg[dlg]
        used = set()
        rows = []
        for _, r in g.iterrows():
            hit = [i for i, k in zip(eg.index, eg.key) if k == r.key and i not in used]
            if not hit:
                continue
            used.add(hit[0])
            rows.append((r, eg.loc[hit[0]]))
        if len(rows) < 4 or len(rows) < 0.8 * len(g):
            continue
        stats["aligned_dialogs"] += 1
        stats["aligned_utts"] += len(rows)
        seqs.append(rows)
    return seqs, stats


def build(seqs):
    eidx = {e: i for i, e in enumerate(EMO)}
    versions = {"meld_hard": [], "el_hard": [], "el_soft": []}
    counts_all, agree, n = [], 0, 0
    for rows in seqs:
        spk = np.array([r.Speaker for r, _ in rows])
        mh = np.zeros((len(rows), K))
        eh = np.zeros((len(rows), K))
        cnt = np.zeros((len(rows), K))
        for t, (r, e) in enumerate(rows):
            mh[t, eidx[r.Emotion]] = 1
            v = np.asarray(e.vote_counts, float)
            cnt[t] = v
            top = np.flatnonzero(v == v.max())
            eh[t, top] = 1.0 / len(top)  # ties split evenly
            agree += float(eh[t, eidx[r.Emotion]] > 0)
            n += 1
        # turn level: first utterance of each speaker run
        idx = np.where(np.r_[True, spk[1:] != spk[:-1]])[0]
        versions["meld_hard"].append((mh[idx], spk[idx]))
        versions["el_hard"].append((eh[idx], spk[idx]))
        versions["el_soft"].append((cnt[idx] / np.maximum(cnt[idx].sum(1, keepdims=True), 1), spk[idx]))
        keep = cnt[idx].sum(1) >= 2
        counts_all.append((cnt[idx], spk[idx], keep))
    return versions, counts_all, agree / n


def main():
    seqs, stats = align()
    versions, counts_all, agree = build(seqs)
    C0, mu = sn.static_W0(counts_all)
    rows = {v: [sn.dialog_stats(p, s) for p, s in versions[v]] for v in versions}
    D = len(seqs)
    point = {v: sn.summarize(rows[v], np.ones(D), C0) for v in versions}
    keys = [k for k in point["meld_hard"] if all(k in point[v] for v in versions)]
    rng = np.random.default_rng(SEED)
    boot = {v: {k: [] for k in keys} for v in versions}
    for _ in range(NBOOT):
        w = rng.multinomial(D, np.ones(D) / D)
        for v in versions:
            b = sn.summarize(rows[v], w, C0)
            for k in keys:
                boot[v][k].append(b[k]["rho_E"] if k in b else np.nan)
    res = {"stats": dict(stats), "label_agreement_el_majority_vs_meld": agree, "keys": keys}
    print(f"aligned dialogs={stats['aligned_dialogs']} of MELD {stats['meld_dialogs']}, utterances={stats['aligned_utts']}, "
          f"EL-majority vs MELD agreement={agree:.3f}")
    for k in keys:
        line = f" {k:9s}"
        for v in versions:
            b = np.array(boot[v][k])
            line += f" {v}={point[v][k]['rho_E']:+.3f}[{np.nanpercentile(b, 2.5):+.3f},{np.nanpercentile(b, 97.5):+.3f}]"
            res.setdefault(v, {})[k] = {"rho_E": point[v][k]["rho_E"], "ci95": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
                                        "n_pairs": point[v][k]["n_pairs"], "trace_E": point[v][k]["trace_E"]}
        d = np.array(boot["el_hard"][k]) - np.array(boot["meld_hard"][k])
        dp = point["el_hard"][k]["rho_E"] - point["meld_hard"][k]["rho_E"]
        line += f" | el_hard-meld={dp:+.3f}[{np.nanpercentile(d, 2.5):+.3f},{np.nanpercentile(d, 97.5):+.3f}]"
        res.setdefault("diff_el_hard_minus_meld", {})[k] = [dp, float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
        print(line)
    (OUT / "pilot_A6_meld_vs_emotionlines.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
