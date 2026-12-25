"""Shared loaders for the paper A revision (external review round 1, 2026-12-25).

load_utt(name)  -> list of (P[T,K] label distributions, speakers[T]) at utterance level
load_turn(name) -> same at turn level (first utterance of each maximal speaker run)
Corpora: emotionlines_friends, emotionlines_emotionpush, m3ed, dailydialog_llm,
emorynlp, iemocap_impro, iemocap_script.
"""
from __future__ import annotations

import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_null_worlds as nw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
EMORY = str(Path(os.environ.get("EMO_DATA", Path(__file__).resolve().parent.parent / "data")) / "emorynlp_softlabels.parquet")
CORPORA = ["emotionlines_friends", "emotionlines_emotionpush", "m3ed", "dailydialog_llm",
           "emorynlp", "iemocap_impro", "iemocap_script"]
LABEL = {"emotionlines_friends": "Friends", "emotionlines_emotionpush": "EmotionPush", "m3ed": "M3ED",
         "dailydialog_llm": "DailyDialog-LLM", "emorynlp": "EmoryNLP", "emorynlp_nodup": "EmoryNLP (no overlap)", "iemocap_impro": "IEMOCAP impr.",
         "iemocap_script": "IEMOCAP scr."}


def load_utt(name):
    if name in ("emorynlp", "emorynlp_nodup"):
        df = pd.read_parquet(EMORY)
        if name == "emorynlp_nodup":  # drop scenes that overlap EmotionLines Friends (r1_friends_emory_overlap.py)
            import json
            drop = set(json.loads((OUT / "r1_friends_emory_overlap.json").read_text())["overlap"])
            df = df[~df.scene_id.isin(drop)]
        out = []
        for _, g in df.groupby("scene_id", sort=True):
            g = g.sort_values("utterance_id")
            lab = np.stack(g["p_dist"].values).argmax(1)
            spk = np.array([s[0] if len(s) else "?" for s in g["speakers"].values])
            out.append((np.eye(7)[lab], spk))
        return out
    return [(p, np.asarray(s)) for p, s in nw.load_dialogs(name)]


def load_turn(name):
    out = []
    for p, s in load_utt(name):
        first = np.r_[True, s[1:] != s[:-1]]
        out.append((p[first], s[first]))
    return out
