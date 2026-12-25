"""Re-run pilot_A_decomp_model_v2 on the full data for corpora whose v2 JSON
was overwritten by pilot_A_decomp_model_v2_long.py (which called v2.run with the
same output name). Writes to results/decomp_v2_full/ so nothing is overwritten.
Note: bootstrap draws differ from the original run (shared RNG), so CIs may
differ in the last digit from logs/pilot_A_decomp_model_v2_<corpus>.log."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_decomp_model_v2 as v2

v2.OUT = Path(__file__).resolve().parent.parent / "results" / "decomp_v2_full"
v2.OUT.mkdir(exist_ok=True)
for nm in sys.argv[1:]:
    v2.run(nm)
