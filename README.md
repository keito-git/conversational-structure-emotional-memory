# Conversational Structure Can Mimic and Conceal Emotional Memory

Code and derived results for the paper of the same title (Keito Inoshita).

## Requirements
Python 3.10 or later with `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, and `matplotlib` (versions used: `requirements.txt`). All analyses run on a laptop CPU.

## Data
Only annotation labels and speaker sequences are used. Paths are relative to the repository root.

| Data set | Source | Expected location |
|---|---|---|
| EmotionLines (Friends, EmotionPush) | Hsu et al. (2018), five crowd votes per utterance | `data/emotionlines_softlabels_v2_bsetd.parquet` |
| M3ED | Zhao et al. (2022), three annotators per utterance | `data/m3ed_softlabels.parquet` |
| DailyDialog-LLM | Five samples of a large language model per utterance of DailyDialog (Li et al., 2017), from our earlier work | included: `data/dailydialog_softlabels_llm.parquet` (labels only, no text) |
| DailyDialog dialogue acts | Li et al. (2017), `dialogues_act_{split}.txt` and `dialogues_{split}.txt` | `data_dailydialog_raw/{train,validation,test}/` |
| EmoryNLP | Zahiri and Choi (2018) | `data/emorynlp_softlabels.parquet` |
| IEMOCAP | Available on application from USC SAIL | `data_iemocap_raw/` (the per-evaluator files of the release) |

EmotionLines, M3ED, EmoryNLP, DailyDialog, and IEMOCAP are not redistributed here; obtain them from their providers. Another location for the label files can be set with the environment variable `EMO_DATA`, and for the DailyDialog text files with `DAILYDIALOG_RAW`.

## Scripts and the results they produce
All scripts are in `src/` and write JSON files to `results/`. The JSON files used in the paper are included. Corpus names are `emotionlines_friends`, `emotionlines_emotionpush`, `m3ed`, `dailydialog_llm`, `emorynlp`, `emorynlp_nodup`, `iemocap_impro`, and `iemocap_script`.

| Paper | Script |
|---|---|
| General lag form vs. linear form (Section 5.3, Figure 2) | `r1_theory_general.py`, `pilot_A_lag_profile.py` |
| Nested null models N0, N1, W1, W2 (Table 2, Appendix A) | `r1_nested_nulls.py` |
| Utterance-level and turn-level lifts under the null models (Table 3) | `r3_lift_units.py` |
| Symmetric and antisymmetric parts of transition matrices, 10,000 permutations, boundary and random removal (Table 4) | `r4_asymmetry.py` (pair-wise directions with 10,000 permutations: `r3_asymmetry.py`; earlier version: `r2_asymmetry.py`) |
| Net-flow and cyclic parts of the antisymmetric matrix (Appendix D) | `r4_asymmetry.py` |
| Exact W1 expectation, excess and its constraint, short dialogues (Figure 3) | `r1_excess_and_short.py` |
| Decomposition into drift, carry-over, and coupling (Table 5, Figure 4) | `pilot_A_decomp_model_v2.py`, `pilot_A_decomp_model_v2_long.py`, `pilot_A_decomp_model_v2_iemocap.py`, `pilot_A_decomp_model_v2_fullrerun.py` |
| Recovery experiment, 100 replications, truncated IEMOCAP (Table 6, Appendix B, Figure 5) | `r2_recovery_sim.py` (argument: corpus name, or `trunc`) |
| False alarms under heterogeneity alone, 500 replications (Appendix B) | `r3_null_reps.py` |
| Absorption by W1 and identifiability of state and carry-over (Propositions 4 and 5, Figure 5(a)) | `r2_absorption_identifiability.py` |
| Calibrated likelihood ratio tests and direct comparison of stable state, carry-over, and state change (Figure 5(b)(c), Appendix C) | `r4_three_models.py` (argument `extra` for the remaining budgets) |
| Simpler decision rules and estimation error of rho (Section 5.5.3, Appendix C) | `r3_budget_identifiability.py`, `r2_absorption_identifiability.py` |
| Next speaker and turn two steps back, matched-information test (Table 7) | `pilot_C_next_speaker.py`, `r2_next_speaker_models.py`, `r1_next_speaker_nodup.py`, `r3_next_speaker_matched.py` |
| Overlap between EmoryNLP and EmotionLines Friends | `r1_friends_emory_overlap.py` |
| Two clocks (Figure 6) | `r1_time_axes.py` |
| Other-dialogue null and same-script control (Table 8) | `pilot_A_null_worlds_other.py`, `pilot_iemocap_same_script.py` |
| Dialogue-act control (Table 9) | `pilot_A_dialog_act.py` |
| Evaluator dependence (Figure 7) | `r1_annotator.py` |
| Result figures | `make_figs_paperA.py`, `make_figs_paperA_r1.py`, `make_fig_absorption_r2.py` (write to `figures/`) |

The remaining `pilot_*` scripts are earlier analyses that the scripts above import or that the paper reports as checks.

## Licence
MIT (see `LICENSE`).
