"""Result figures added in the paper A revision (external review round 1).
fig_excess.pdf    : non-parametric excess over the exact W1 expectation, d_s(k) and d_o(k),
                    with 95% dialogue-bootstrap intervals (r1_excess_and_short.py)
fig_clocks.pdf    : excess of same-speaker pairs by conversation gap, for the speaker's
                    next turn (m = 1) and later own turns (m = 2), Friends and EmoryNLP
                    (r1_time_axes.py)
fig_annotator.pdf : same-minus-different evaluator agreement D(k) for same-speaker pairs
                    in IEMOCAP under three centrings (r1_annotator.py)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C_S, C_O, GREY = "#1f3b73", "#e07b39", "#7a7a7a"
FMT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", "\u2212"))


def fig_excess():
    corp = [("emotionlines_friends", "Friends"), ("emorynlp", "EmoryNLP"), ("m3ed", "M3ED"),
            ("dailydialog_llm", "DailyDialog-LLM"), ("iemocap_impro", "IEMOCAP improvised"), ("iemocap_script", "IEMOCAP scripted")]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex=True)
    for ax, (nm, lab) in zip(axs.flat, corp):
        d = json.loads((RES / f"r1_excess_short_{nm}.json").read_text())
        k = np.arange(1, 17)
        for key, col, name in (("same", C_S, "Same speaker $d_{\\mathrm{s}}(k)$"), ("other", C_O, "Different speakers $d_{\\mathrm{o}}(k)$")):
            v = np.array(d[f"d_{key}"], float); lo = np.array(d[f"lo_{key}"], float); hi = np.array(d[f"hi_{key}"], float)
            ok = np.array(d[f"n_{key}"]) > 30
            ax.fill_between(k[ok], lo[ok], hi[ok], color=col, alpha=0.2, lw=0)
            ax.plot(k[ok], v[ok], color=col, lw=1.2, marker="o", ms=2.2, label=name)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(lab); ax.set_xticks([1, 4, 8, 12, 16]); ax.yaxis.set_major_formatter(FMT)
    for ax in axs[1]:
        ax.set_xlabel("Lag $k$ (turns)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Excess over W1")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(); fig.savefig(OUT / "fig_excess.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_excess.png", dpi=200, bbox_inches="tight")


def fig_clocks():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=True)
    for ax, (nm, lab) in zip(axs, [("emotionlines_friends", "Friends"), ("emorynlp", "EmoryNLP")]):
        d = json.loads((RES / f"r1_time_axes_{nm}.json").read_text())
        gb = d["gap_bins"]; ex = np.array(d["excess"], float); lo = np.array(d["lo"], float); hi = np.array(d["hi"], float); n = np.array(d["n"])
        labels = [f"{gb[i]}" if gb[i + 1] - gb[i] == 1 else f"{gb[i]}\u2013{gb[i+1]-1}" for i in range(len(gb) - 1)]
        labels[-1] = f"{gb[-2]}+"
        keep = np.flatnonzero((n[:, :2] > 30).any(1))
        ex, lo, hi, n = ex[keep], lo[keep], hi[keep], n[keep]; labels = [labels[i] for i in keep]
        x = np.arange(len(labels))
        for j, (col, name, off) in enumerate(((C_S, "Speaker's next turn ($m = 1$)", -0.12), (C_O, "Second own turn ($m = 2$)", 0.12))):
            ok = n[:, j] > 30
            ax.errorbar(x[ok] + off, ex[ok, j], yerr=[ex[ok, j] - lo[ok, j], hi[ok, j] - ex[ok, j]], fmt="o", ms=3, color=col, lw=1, capsize=1.5, label=name)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_title(lab); ax.set_xlabel("Conversation gap $g$ (turns)")
        ax.yaxis.set_major_formatter(FMT)
    axs[0].set_ylabel("Excess over W1")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); fig.savefig(OUT / "fig_clocks.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_clocks.png", dpi=200, bbox_inches="tight")


def fig_annotator():
    r = json.loads((RES / "r1_annotator_iemocap.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=True)
    cols = {"raw": "#9a9a9a", "pref": C_O, "pref+speaker": C_S}
    names = {"raw": "No centring", "pref": "Evaluator preference removed", "pref+speaker": "Preference and speaker impression removed"}
    for ax, (kind, lab) in zip(axs, [("impro", "IEMOCAP improvised"), ("script", "IEMOCAP scripted")]):
        for mode in ("raw", "pref", "pref+speaker"):
            x = r[kind][mode]; D = np.array(x["D"], float)[:, 0]; lo = np.array(x["lo"], float)[:, 0]; hi = np.array(x["hi"], float)[:, 0]
            k = np.arange(1, len(D) + 1); ok = np.isfinite(D) & (k % 2 == 0)  # same-speaker pairs in a dyad fall on even lags
            ax.fill_between(k[ok], lo[ok], hi[ok], color=cols[mode], alpha=0.18, lw=0)
            ax.plot(k[ok], D[ok], color=cols[mode], lw=1.2, marker="o", ms=2.2, label=names[mode])
        ax.axhline(0, color=GREY, lw=0.6); ax.set_title(lab); ax.set_xlabel("Lag $k$ (turns), same speaker, even lags")
        ax.set_xticks([2, 4, 8, 12, 16]); ax.yaxis.set_major_formatter(FMT)
    axs[0].set_ylabel("Evaluator gap $D(k)$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_annotator.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_annotator.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    fig_excess(); fig_clocks(); fig_annotator()
