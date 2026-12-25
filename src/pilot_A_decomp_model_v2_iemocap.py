"""Run pilot_A_decomp_model_v2 on IEMOCAP (improvised / scripted), turn level
(first utterance of each speaker run), label = mean evaluator vector."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl
import pilot_A_null_worlds as nw
import pilot_A_decomp_model_v2 as v2


def make_loader(kind):
    def load(name):
        out = []
        for p, spk in nw.load_dialogs(f"iemocap_{kind}"):
            first = np.r_[True, spk[1:] != spk[:-1]]
            out.append((p[first], spk[first], None))
        return out
    return load


for kind in sys.argv[1:]:
    tl.base.load = make_loader(kind)
    v2.run(f"iemocap_{kind}")
