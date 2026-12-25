"""Internal review R2-W3: is there within-dialogue drift of each speaker's
emotion composition? For dialogues with >= MIN_T turns (turn level), for each
speaker with >= 6 turns, the squared distance between the mean label
distribution of the first and second half of that speaker's turns, averaged
over speakers. Null: shuffle the order of that speaker's turns (200 draws)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl

MIN_T = 16
rng = np.random.default_rng(20261222)
res = {}
for nm in sys.argv[1:]:
    obs, null = [], []
    for c, spk, keep in tl.base.load(f"{nm}__turnfirst"):
        p = c / np.maximum(c.sum(1, keepdims=True), 1)
        if len(p) < MIN_T:
            continue
        for s in np.unique(spk):
            q = p[spk == s]
            if len(q) < 6:
                continue
            h = len(q) // 2
            f = lambda x: float(((x[:h].mean(0) - x[h:].mean(0)) ** 2).sum())
            obs.append(f(q))
            null.append(np.mean([f(q[rng.permutation(len(q))]) for _ in range(200)]))
    obs, null = np.array(obs), np.array(null)
    d = obs - null
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    res[nm] = dict(n_speakers=len(d), obs=float(obs.mean()), null=float(null.mean()),
                   ratio=float(obs.mean() / null.mean()), diff_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(f"{nm}: speakers={len(d)} first-vs-second-half distance obs={obs.mean():.4f} null={null.mean():.4f} ratio={obs.mean()/null.mean():.2f} diff CI=[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]")
Path(__file__).resolve().parent.parent.joinpath("results", "pilot_A_drift_test.json").write_text(json.dumps(res, indent=1))
