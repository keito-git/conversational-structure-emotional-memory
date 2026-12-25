"""Share of raw turn-level lag-k covariance explained by speaker-level composition.
Uses the same retained pairs as pilot_A_speaker_null.py (no bootstrap)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_speaker_null as sn

for nm in sys.argv[1:]:
    name = f"{nm}__turnfirst"
    dialogs = sn.tl.base.load(name)
    C0, mu = sn.static_W0(dialogs)
    mm = np.outer(mu, mu)
    rows = sn.collect(dialogs)
    off = ~np.eye(sn.K, dtype=bool)
    print("==", nm)
    for k in sn.LAGS:
        for typ in ("same", "cross"):
            n = sum(r[(k, typ)][0] for r in rows if (k, typ) in r)
            if n == 0:
                continue
            obs = sum(r[(k, typ)][1] for r in rows if (k, typ) in r) / n - mm
            bas = sum(r[(k, typ)][2] for r in rows if (k, typ) in r) / n - mm
            rr = (obs * C0).sum() / (C0 * C0).sum()
            rb = (bas * C0).sum() / (C0 * C0).sum()
            print(f" k{k}_{typ:5s} raw_rho={rr:+.3f} speakercomp_rho={rb:+.3f} share={rb/rr if rr else float('nan'):.2f}"
                  f" share_offnorm={np.linalg.norm(bas[off])/np.linalg.norm(obs[off]):.2f}")
