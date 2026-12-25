"""IEMOCAP self-reports vs observers (internal review R1, item A2).

In improvised dialogues each actor labelled his/her own utterances
(EmoEvaluation/Self-evaluation/<dialog>_{f1,m1}_cat.txt). A sequence built
from the two actors' self-reports has a different 'annotator' for each
speaker, so a cross-speaker transition in it cannot come from one observer's
label carry-over. We compare, on exactly the same turns (turn level, both
self-reports present):
  self : p_t = the speaker's own self-report
  obs  : p_t = mean of the three observers
  obs1 : one observer's labels only (the first evaluator), the single-observer
         analogue of 'self'
The speaker-composition residual rho_E (pilot_A_speaker_null) is computed with
the observers' static covariance as the common reference C0.
Also: same-speaker lag-2 persistence for self vs obs1 (diagonal share).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_speaker_null as sn  # noqa: E402
from iemocap_load import EMO, K, load_iemocap, parse_labels  # noqa: E402
from pilot_iemocap import per_dialog as obs_stats  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NBOOT = 1000
SEED = 20261222


def self_labels(root: Path, dname: str, frustration: str):
    lab = {}
    for f in root.glob(f"Session*/dialog/EmoEvaluation/Self-evaluation/{dname}_[fm]1_cat.txt"):
        for line in f.read_text(errors="ignore").splitlines():
            if " " not in line:
                continue
            uid, rest = line.split(" ", 1)
            labs = parse_labels(rest, frustration)
            if labs:
                v = np.zeros(K)
                for x in labs:
                    v[EMO.index(x)] += 1.0 / len(labs)
                lab[uid] = v
    return lab


def main(root, frustration="anger"):
    root = Path(root)
    dialogs = load_iemocap(root, frustration)
    # common reference C0 from observers over all dialogues
    S, nS, sp, n = 0, 0, 0, 0
    for d in dialogs:
        r = obs_stats(d)
        S = S + r["S"]; nS += r["nS"]; sp = sp + r["sp"]; n += r["n"]
    mu = sp / n
    C0 = S / nS - np.outer(mu, mu)
    rows = {"self": [], "obs": [], "obs1": []}
    persist = {"self": [], "obs1": []}
    used = 0
    for d in dialogs:
        if d["kind"] != "impro":
            continue
        sl = self_labels(root, d["name"], frustration)
        if not sl:
            continue
        spk = d["spk"]
        idx = np.where(np.r_[True, spk[1:] != spk[:-1]])[0]
        V = d["V"][:, idx]
        utts = [d["utts"][i] for i in idx]
        s = spk[idx]
        keep = [t for t, u in enumerate(utts) if u in sl and not np.isnan(V[0, t, 0])
                and np.isfinite(np.nanmean(V[:, t, 0]))]
        if len(keep) < 8:
            continue
        used += 1
        keep = np.array(keep)
        ps = np.array([sl[utts[t]] for t in keep])
        po = np.nanmean(V[:, keep], axis=0)
        p1 = V[0, keep]
        ss = s[keep]
        rows["self"].append(sn.dialog_stats(ps, ss))
        rows["obs"].append(sn.dialog_stats(po, ss))
        rows["obs1"].append(sn.dialog_stats(p1, ss))
        for tag, p in (("self", ps), ("obs1", p1)):
            same = [float(p[t] @ p[t + 2]) for t in range(len(p) - 2) if ss[t] == ss[t + 2]]
            persist[tag].append((sum(same), len(same)))
    D = used
    res = {"n_dialogs": D}
    rng = np.random.default_rng(SEED)
    W = [rng.multinomial(D, np.ones(D) / D) for _ in range(NBOOT)]
    print(f"== IEMOCAP improvised with both self-reports: {D} dialogs (frustration={frustration})")
    for key in ("k1_cross", "k2_same", "k3_cross"):
        line = f" {key:9s}"
        for tag in rows:
            pt = sn.summarize(rows[tag], np.ones(D), C0)
            if key not in pt:
                continue
            bs = [sn.summarize(rows[tag], w, C0).get(key, {}).get("rho_E", np.nan) for w in W]
            lo, hi = np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
            res.setdefault(tag, {})[key] = [pt[key]["rho_E"], float(lo), float(hi), pt[key]["n_pairs"]]
            line += f" {tag}={pt[key]['rho_E']:+.3f}[{lo:+.3f},{hi:+.3f}]"
        print(line)
    for tag, v in persist.items():
        arr = np.array(v)
        pt = arr[:, 0].sum() / arr[:, 1].sum()
        bs = []
        for w in W:
            bs.append((w * arr[:, 0]).sum() / (w * arr[:, 1]).sum())
        res[f"same_speaker_lag2_agree_{tag}"] = [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        print(f" same-speaker lag-2 label agreement ({tag}): {pt:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
    (OUT / f"pilot_iemocap_self_frus-{frustration}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
