"""Figures for paper A (results only; method figure is made separately).
fig_zigzag.pdf : turn-level autocorrelation, real vs W1 (200 draws, 95% band),
                 with P_same(k) on a twin axis, for four corpora.
fig_decomp.pdf : component shares at partner lag 1 and own-turn lag 2,
                 parsed from the full-data decomposition logs."""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_null_worlds import load_dialogs, turns

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
C_REAL, C_NULL, C_PS = "#1f3b73", "#e07b39", "#7a7a7a"

def p_same(name, kmax=20):
    ps = []
    S = [np.array([s for s, _ in turns(p, spk)]) for p, spk in load_dialogs(name)]
    for k in range(1, kmax + 1):
        a = [(s[:-k] == s[k:]) for s in S if len(s) > k]
        ps.append(np.concatenate(a).mean() if a else np.nan)
    return np.array(ps)

def fig_zigzag():
    corp = [("m3ed", "M3ED"), ("emotionlines_emotionpush", "EmotionPush"),
            ("dailydialog_llm", "DailyDialog-LLM"), ("emotionlines_friends", "Friends")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True)
    for ax, (nm, lab) in zip(axs, corp):
        d = json.load(open(ROOT / "results" / f"pilot_A_null_worlds_{nm}.json"))
        KM = 16; k = np.arange(1, KM + 1)
        ax.fill_between(k, d["W1"]["acf_lo"][:KM], d["W1"]["acf_hi"][:KM], color=C_NULL, alpha=0.25, lw=0)
        ax.plot(k, d["W1"]["acf_mean"][:KM], color=C_NULL, lw=1.2, label="W1 (no memory)")
        ax.plot(k, d["real"]["acf"][:KM], color=C_REAL, lw=1.4, marker="o", ms=2.5, label="Real")
        ax2 = ax.twinx(); ax2.plot(k, p_same(nm, len(k)), color=C_PS, lw=0, marker="x", ms=3, alpha=0.8, label=r"$P_{\mathrm{same}}(k)$")
        ax2.set_ylim(0, 1.05); ax2.spines["top"].set_visible(False)
        if ax is not axs[-1]: ax2.set_yticklabels([])
        else: ax2.set_ylabel(r"$P_{\mathrm{same}}(k)$")
        ax.set_title(lab); ax.set_xlabel("Lag $k$ (turns)"); ax.set_xticks([1, 4, 8, 12, 16])
    axs[0].set_ylabel("Autocorrelation $r(k)$")
    h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); fig.savefig(OUT / "fig_zigzag.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_zigzag.png", dpi=200, bbox_inches="tight")

def parse(log):
    t = Path(log).read_text()
    g = lambda pat: {a: float(b) for a, b in re.findall(r"(\w+)=([0-9.]+) \[", re.search(pat + r".*", t).group(0))}
    return g(r"partner lag1"), g(r"same lag\d")

def fig_decomp():
    corp = [("emotionlines_friends", "Friends"), ("emotionlines_emotionpush", "EmotionPush"), ("m3ed", "M3ED"),
            ("dailydialog_llm", "DailyDialog-LLM"), ("emorynlp", "EmoryNLP"),
            ("iemocap_impro", "IEMOCAP impr."), ("iemocap_script", "IEMOCAP scr.")]
    logs = {nm: ROOT / "logs" / (f"pilot_A_emorynlp_decomp.log" if nm == "emorynlp" else f"pilot_A_decomp_model_v2_{nm}.log") for nm, _ in corp}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    cols = {"heterogeneity": "#c9d3e6", "drift": "#8fa8d6", "partner": "#e07b39", "self": "#1f3b73"}
    names = {"heterogeneity": "Heterogeneity", "drift": "Drift", "partner": "Partner coupling", "self": "Self carry-over"}
    for ax, idx, ttl, comps in [(axs[0], 0, "Partner correlation, lag 1", ["heterogeneity", "drift", "partner"]),
                                (axs[1], 1, "Own-turn correlation, lag 2", ["heterogeneity", "drift", "self"])]:
        y = np.arange(len(corp))[::-1]
        for yi, (nm, lab) in zip(y, corp):
            sh = parse(logs[nm])[idx]; left = 0
            if idx == 0 and nm in ("emotionlines_friends", "emorynlp"):
                sh = {"heterogeneity": sh["heterogeneity"], "drift": sh.get("drift", 0) + sh.get("partner", 0), "partner": 0.0}
                ax.barh(yi, sh["drift"], left=sh["heterogeneity"], color="none", edgecolor="#555555", hatch="////", lw=0.5, label="Drift + coupling (not separable)" if nm == "emotionlines_friends" else None)
                ax.barh(yi, sh["heterogeneity"], color=cols["heterogeneity"], edgecolor="white", lw=0.5); continue
            for c in comps:
                v = min(sh.get(c, 0), max(0, 1 - left)) if c != comps[0] else sh.get(c, 0)
                ax.barh(yi, v, left=left, color=cols[c], edgecolor="white", lw=0.5, label=names[c] if yi == y[0] else None)
                left += v
        ax.set_yticks(y); ax.set_yticklabels([l for _, l in corp]); ax.set_xlim(0, 1); ax.set_title(ttl)
        ax.set_xlabel("Share of observed correlation")
        from matplotlib.patches import Patch
        hd = [Patch(facecolor=cols[c], label=names[c]) for c in comps]
        if idx == 0: hd.append(Patch(facecolor="none", edgecolor="#555555", hatch="////", label="Drift + coupling"))
        ax.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2 if idx == 0 else 3, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_decomp.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_decomp.png", dpi=200, bbox_inches="tight")

if __name__ == "__main__":
    fig_decomp(); fig_zigzag()
