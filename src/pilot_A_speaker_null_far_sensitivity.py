"""Sensitivity of the speaker-composition residual to the far-pair distance.
Runs pilot_A_speaker_null with FAR in {5, 7, 10} (fewer bootstrap/permutation
draws). Output: results/far_sensitivity/pilot_A5_<corpus>__turnfirst_far<F>.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_speaker_null as sn

F, corpus = int(sys.argv[1]), sys.argv[2]
sn.FAR, sn.NBOOT, sn.NPERM = F, 300, 50
sn.OUT = Path(__file__).resolve().parent.parent / "results" / "far_sensitivity"
sn.OUT.mkdir(exist_ok=True)
orig_run = sn.run
name = f"{corpus}__turnfirst"
# write with a FAR-specific file name
import json
_write = Path.write_text
def run_far():
    sn.run(name)
    p = sn.OUT / f"pilot_A5_{name}.json"
    p.rename(sn.OUT / f"pilot_A5_{name}_far{F}.json")
run_far()
