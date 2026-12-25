"""Result figure added in the paper A revision (external review round 2).
fig_absorption.pdf: (a) share of a copy-type carry-over that the W1 excess recovers, by
turns per speaker: theory R(n, rho) (Proposition 4), simulated alternating dyads, and
IEMOCAP dialogues truncated to T turns (n = T/2); (b) power at a 5% false-alarm rate to
tell model B (carry-over, rho = 0.3) from model A (stable state) in one two-speaker
dialogue, for four decision rules (r2_absorption_identifiability.py, r2_recovery_sim.py).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r2_absorption_identifiability import R

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, GREY = "#1f3b73", "#e07b39", "#7a7a7a"
FMT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", "\u2212"))

d = json.loads((RES / "r2_absorption_identifiability.json").read_text())
tr = json.loads((RES / "r2_recovery_trunc_iemocap.json").read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.6))
nn = np.arange(2, 101)
for rho, col in ((0.3, C1), (0.8, C2)):
    a.plot(nn, [R(n, rho) for n in nn], color=col, lw=1.3)
    ns = [2, 3, 4, 5, 10, 20, 50]
    a.plot(ns, [d["part1"]["synthetic"][f"rho{rho}|n{n}"]["hat_over_true"] for n in ns], "o", ms=3.5, color=col, mfc="white", mew=1.0)
    cond = "self" if rho == 0.3 else "het+longmemory"
    Ts = [5, 10, 20, 40]
    a.plot([T / 2 for T in Ts], [tr[f"T{T}|{cond}"]["s"]["ratio"] for T in Ts], "s", ms=3.5, color=col)
a.text(4.2, 0.62, "$\\rho = 0.3$", color=C1, ha="right", fontsize=8)
a.text(30, 0.62, "$\\rho = 0.8$", color=C2, ha="left", fontsize=8)
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([], [], color=GREY, lw=1.3, label="Theory $R(n, \\rho)$"),
                  Line2D([], [], color=GREY, marker="o", mfc="white", ls="", ms=3.5, label="Simulated dyads"),
                  Line2D([], [], color=GREY, marker="s", ls="", ms=3.5, label="Truncated IEMOCAP")],
         frameon=False, fontsize=7, loc="lower right")
a.set_xscale("log"); a.set_xticks([2, 5, 10, 20, 50, 100]); a.set_xticklabels(["2", "5", "10", "20", "50", "100"])
a.set_xlabel("Turns per speaker $n$"); a.set_ylabel("Recovered share of carry-over")
a.set_ylim(-0.02, 1.02); a.yaxis.set_major_formatter(FMT); a.set_title("(a) Absorption by W1", loc="left")
ns = [2, 3, 5, 10, 20, 50, 100]
for key, lab, ls, col in (("oracle", "Likelihood ratio, known", "-", C1), ("fitted", "Fitted likelihoods", "--", C1),
                          ("w1", "W1 excess", "-", C2), ("decay", "Markov decay", "--", C2)):
    b.plot(ns, [d["part2"][f"rho0.3|one_dialogue|n{n}"][key] for n in ns], ls, marker="o", ms=3, color=col, lw=1.2, label=lab)
b.axhline(0.05, color=GREY, lw=0.6, ls=":")
b.set_xscale("log"); b.set_xticks(ns); b.set_xticklabels([str(n) for n in ns])
b.set_xlabel("Turns per speaker $n$"); b.set_ylabel("Power at 5% false alarms")
b.set_ylim(-0.02, 1.02); b.yaxis.set_major_formatter(FMT); b.set_title("(b) State or carry-over in one dialogue", loc="left")
b.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.6, borderaxespad=0.2)
fig.tight_layout(w_pad=2.5)
fig.savefig(OUT / "fig_absorption.pdf"); fig.savefig(OUT / "fig_absorption.png", dpi=200)
