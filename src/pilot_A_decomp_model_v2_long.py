"""Robustness: run pilot_A_decomp_model_v2 on text corpora restricted to long
dialogues (>= MINT turns), to see whether tau_p / tau_d stay at the lower
bound because short dialogues carry little long-lag information."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl
import pilot_A_decomp_model_v2 as v2

MINT = int(sys.argv[1])
# Write to a separate folder; the first run (12/23) overwrote the full-data v2 JSONs.
v2.OUT = Path(__file__).resolve().parent.parent / "results" / f"decomp_v2_long{MINT}"
v2.OUT.mkdir(exist_ok=True)
orig = tl.base.load
for nm in sys.argv[2:]:
    def load(name, _o=orig):
        out = []
        for c, spk, keep in _o(name):
            if len(c) >= MINT:
                out.append((c, spk, keep))
        return out
    tl.base.load = load
    v2.run(nm)
    tl.base.load = orig
