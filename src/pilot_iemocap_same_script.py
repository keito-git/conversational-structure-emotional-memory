"""External review 2, item 5: same script, different actors (IEMOCAP scripted).

Each of the 7 scripts is performed by 5 actor pairs (sessions), twice per pair
(F/M takes). Utterance segmentation differs between performances, so each
performance's words are aligned to a reference word sequence of the script
(difflib on normalised words). For utterance u of performance P its
script-expected label m_u is the overlap-weighted mean label of the
utterances of the SAME ROLE (speaker letter) in performances of OTHER
sessions (other actor pairs) that cover the same reference words.

Analyses (utterance level, p = mean evaluator vector, centred by the global
mean of scripted utterances):
 (a) position agreement: R^2 of p on m (one slope), against m taken from a
     shifted position (m of the utterance >= 5 positions away, same role).
 (b) cross-speaker lag-1 coupling c = mean <x_t, x_{t+1}> over adjacent
     utterances of different speakers, normalised by mean |x|^2, for
     x = p (raw) and x = r = p - b m (script-expected part removed).
     Null for each: shuffle each speaker's utterances within the performance
     (heterogeneity of the performance), 200 draws.
Dialogue-level bootstrap over performances, and a script-level bootstrap
(resample the 7 scripts) for the key differences.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from iemocap_load import load_iemocap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all"
OUT = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(20261222)


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def read_text(sess_dir, dname):
    f = sess_dir / "dialog/transcriptions" / f"{dname}.txt"
    out = {}
    for line in f.read_text(errors="ignore").splitlines():
        m = re.match(r"(\S+) \[[^\]]*\]:\s*(.*)$", line)
        if m:
            out[m.group(1)] = words(m.group(2))
    return out


def main():
    ds = [d for d in load_iemocap(ROOT, "anger") if d["kind"] == "script"]
    perf = []
    for d in ds:
        txt = read_text(ROOT / d["session"], d["name"])
        ok = ~np.all(np.isnan(d["V"][:, :, 0]), axis=0)
        p = np.nanmean(d["V"], axis=0)
        script = re.search(r"(script\d+_\d)", d["name"]).group(1)
        perf.append(dict(name=d["name"], session=d["session"], script=script, spk=d["spk"],
                         p=p, ok=ok, w=[txt.get(u, []) for u in d["utts"]]))
    # reference = longest performance of each script
    ref = {}
    for s in sorted({x["script"] for x in perf}):
        cand = [x for x in perf if x["script"] == s]
        best = max(cand, key=lambda x: sum(len(w) for w in x["w"]))
        ref[s] = [t for w in best["w"] for t in w]
    # map each utterance to a set of reference word indices
    for x in perf:
        flat, owner = [], []
        for i, w in enumerate(x["w"]):
            flat += w; owner += [i] * len(w)
        sm = difflib.SequenceMatcher(None, flat, ref[x["script"]], autojunk=False)
        cover = [set() for _ in x["w"]]
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                cover[owner[a + k]].add(b + k)
        x["cover"] = cover
        x["pos"] = np.array([np.median(list(c)) if c else np.nan for c in cover])
    allp = np.concatenate([x["p"][x["ok"]] for x in perf])
    mu = allp.mean(0)
    # script-expected label from other sessions, same role
    for x in perf:
        m = np.full_like(x["p"], np.nan)
        for i, c in enumerate(x["cover"]):
            if not c or not x["ok"][i]:
                continue
            acc, wsum = np.zeros(7), 0.0
            for y in perf:
                if y["script"] != x["script"] or y["session"] == x["session"]:
                    continue
                for j, cj in enumerate(y["cover"]):
                    if y["spk"][j] != x["spk"][i] or not y["ok"][j]:
                        continue
                    ov = len(c & cj)
                    if ov:
                        acc += ov * y["p"][j]; wsum += ov
            if wsum:
                m[i] = acc / wsum
        x["m"] = m
    # (a) position agreement
    P, M, Ms = [], [], []
    for x in perf:
        n = len(x["p"])
        for i in range(n):
            if np.isnan(x["m"][i, 0]):
                continue
            # shifted control: same role, >=5 utterances away, with m defined
            js = [j for j in range(n) if abs(j - i) >= 5 and x["spk"][j] == x["spk"][i] and not np.isnan(x["m"][j, 0])]
            if not js:
                continue
            P.append(x["p"][i] - mu); M.append(x["m"][i] - mu); Ms.append(x["m"][rng.choice(js)] - mu)
    P, M, Ms = map(np.array, (P, M, Ms))

    def r2(Y, X):
        b = (X * Y).sum() / (X * X).sum()
        return 1 - ((Y - b * X) ** 2).sum() / (Y * Y).sum(), b

    r2_same, b = r2(P, M)
    r2_shift, _ = r2(P, Ms)
    print(f"(a) n_utts={len(P)}  R2(same position, other actors)={r2_same:.3f} slope={b:.2f}  R2(shifted position)={r2_shift:.3f}")

    # (b) coupling
    def coupling(xs):
        num, n, den, nd = 0.0, 0, 0.0, 0
        for X, spk in xs:
            v = ~np.isnan(X[:, 0])
            den += (X[v] ** 2).sum(); nd += v.sum()
            for t in range(len(X) - 1):
                if spk[t] != spk[t + 1] and v[t] and v[t + 1]:
                    num += X[t] @ X[t + 1]; n += 1
        return (num / n) / (den / nd)

    def shuffle(xs):
        out = []
        for X, spk in xs:
            Y = X.copy()
            for s in np.unique(spk):
                idx = np.flatnonzero((spk == s) & ~np.isnan(X[:, 0]))
                Y[idx] = X[rng.permutation(idx)]
            out.append((Y, spk))
        return out

    def series(sel, kind):
        xs = []
        for x in sel:
            keep = ~np.isnan(x["m"][:, 0]) & x["ok"]
            X = np.where(keep[:, None], x["p"] - mu, np.nan)
            if kind == "resid":
                X = np.where(keep[:, None], (x["p"] - mu) - b * (x["m"] - mu), np.nan)
            xs.append((X, x["spk"]))
        return xs

    def stats(sel, nperm=200):
        res = {}
        for kind in ("raw", "resid"):
            xs = series(sel, kind)
            c = coupling(xs)
            null = np.mean([coupling(shuffle(xs)) for _ in range(nperm)])
            res[kind] = (c, null, c - null)
        return res

    full = stats(perf)
    for kind, (c, null, d) in full.items():
        print(f"(b) {kind:5s} cross-speaker lag-1 coupling={c:+.3f} within-speaker-shuffle null={null:+.3f} excess={d:+.3f}")
    # bootstraps of excess (performance level and script level)
    boot = {"perf": {"raw": [], "resid": []}, "script": {"raw": [], "resid": []}}
    scripts = sorted({x["script"] for x in perf})
    for it in range(300):
        sel = [perf[i] for i in rng.integers(0, len(perf), len(perf))]
        s = stats(sel, nperm=20)
        for k in ("raw", "resid"):
            boot["perf"][k].append(s[k][2])
        ss = rng.choice(scripts, len(scripts))
        sel = [x for sc in ss for x in perf if x["script"] == sc]
        s = stats(sel, nperm=20)
        for k in ("raw", "resid"):
            boot["script"][k].append(s[k][2])
    out = dict(n_perf=len(perf), r2_same=r2_same, r2_shift=r2_shift, slope=b,
               coupling={k: dict(obs=v[0], null=v[1], excess=v[2]) for k, v in full.items()})
    for lvl in boot:
        for k in boot[lvl]:
            lo, hi = np.percentile(boot[lvl][k], [2.5, 97.5])
            out.setdefault("ci", {})[f"{lvl}_{k}"] = [float(lo), float(hi)]
            print(f"   excess {k:5s} 95% CI ({lvl}-level bootstrap) [{lo:+.3f},{hi:+.3f}]")
    (OUT / "pilot_iemocap_same_script.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
