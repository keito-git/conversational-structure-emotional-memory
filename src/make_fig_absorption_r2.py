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
OUT = ROOT / "論文A_原稿" / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, GREY = "#1f3b73", "#e07b39", "#7a7a7a"
FMT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", "\u2212"))

d = json.loads((RES / "r2_absorption_identifiability.json").read_text())
tr = json.loads((RES / "r2_recovery_trunc_iemocap.json").read_text())
b3 = json.loads((RES / "r3_budget_identifiability.json").read_text())
fig, (a, b, cc) = plt.subplots(1, 3, figsize=(7.2, 2.95))
nn = np.arange(2, 101)
for rho, col in ((0.3, C1), (0.8, C2)):
    a.plot(nn, [R(n, rho) for n in nn], color=col, lw=1.3)
    ns = [2, 3, 4, 5, 10, 20, 50]
    a.plot(ns, [d["part1"]["synthetic"][f"rho{rho}|n{n}"]["hat_over_true"] for n in ns], "o", ms=3.5, color=col, mfc="white", mew=1.0)
    cond = "self" if rho == 0.3 else "het+longmemory"
    Ts = [5, 10, 20, 40]
    a.plot([T / 2 for T in Ts], [tr[f"T{T}|{cond}"]["s"]["ratio"] for T in Ts], "s", ms=3.5, color=col)
a.text(4.4, 0.64, "$\\rho = 0.3$", color=C1, ha="right", fontsize=8)
a.text(30, 0.62, "$\\rho = 0.8$", color=C2, ha="left", fontsize=8)
from matplotlib.lines import Line2D
a.legend(fontsize=6.3, handles=[Line2D([], [], color=GREY, lw=1.3, label="Theory $R(n, \\rho)$"),
                  Line2D([], [], color=GREY, marker="o", mfc="white", ls="", ms=3.5, label="Simulated dyads"),
                  Line2D([], [], color=GREY, marker="s", ls="", ms=3.5, label="Truncated IEMOCAP")],
         frameon=False, loc="lower right")
a.set_xscale("log"); a.set_xticks([2, 5, 10, 20, 50, 100]); a.set_xticklabels(["2", "5", "10", "20", "50", "100"])
a.set_xlabel("Turns per speaker $n$"); a.set_ylabel("Recovered share of carry-over")
a.set_ylim(-0.02, 1.02); a.yaxis.set_major_formatter(FMT); a.set_title("(a) How much survives W1?", loc="left")
b4 = json.loads((RES / "r4_three_models.json").read_text())
C3 = "#7f7f7f"
LINES = (("test_A_vs_B|gen_B", "Carry-over detected (A vs B)", "-", C1),
         ("test_A_vs_B|gen_Cu", "State change read as carry-over", "--", C2),
         ("test_Cu_vs_B|gen_B", "Carry-over detected (C vs B)", "-.", C3))


def draw(ax, keyf, ns, title, xlabel, legend_loc=None):
    for key, lab, ls, col in LINES:
        v = np.array([b4[keyf(n)][key] for n in ns])
        ax.fill_between(ns, np.clip(v[:, 0] - v[:, 1], 0, 1), np.clip(v[:, 0] + v[:, 1], 0, 1), color=col, alpha=0.13, lw=0)
        ax.plot(ns, v[:, 0], ls, marker="o", ms=2.6, color=col, lw=1.1, label=lab)
    ax.axhline(0.05, color=GREY, lw=0.6, ls=":")
    ax.set_xscale("log"); ticks = [n for n in ns if n in (2, 3, 5, 10, 20, 50, 100, 40)]
    ax.set_xticks(ticks); ax.set_xticklabels([str(n) for n in ticks]); ax.minorticks_off()
    ax.set_xlabel(xlabel); ax.set_ylabel("Rejection rate" if ax is b else "")
    ax.set_ylim(-0.02, 1.02); ax.yaxis.set_major_formatter(FMT); ax.set_title(title, loc="left")
    if legend_loc:
        ax.legend(frameon=False, fontsize=6.2, loc=legend_loc, handlelength=2.0)


draw(b, lambda n: f"rho0.3|one_dialogue|n{n}", [2, 3, 5, 10, 20, 50, 100], "(b) Separable in one dialogue?", "Turns per speaker $n$ (one dialogue, $\\rho = 0.3$)")
draw(cc, lambda n: f"rho0.1|B500|n{n}", [2, 3, 4, 5, 10, 20, 40, 100], "(c) State change as memory?", "Turns per speaker $n$ (500 turns, $\\rho = 0.1$)")
h, l = b.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.6, 0.0), handlelength=2.2)
fig.tight_layout(w_pad=1.2, rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig_absorption.pdf"); fig.savefig(OUT / "fig_absorption.png", dpi=200)
