# The Storm After the Calm

Code for **"The Storm After the Calm: Forecasting Sympathetic Stress Onset from Wearable Data in Frontline Leaders"**
by Faustina Mley Nartey, Corinna Rott and Ioannis Pavlidis (submitted to the *IEEE Journal of Biomedical and Health Informatics*).

After at least 15 minutes of calm, the **SNS-Trajectory model** (a logistic regression on four features of the
Kubios SNS index) estimates the probability that a stress episode starts within the next 10 minutes. It is
evaluated on held-out participants against a base rate and a persistence baseline, both pooled and per participant.

## Repository layout

```
data/          the raw window file goes here (see data/README.md)
src/           all analysis code, one file per part of the paper
outputs/       created by the code: windows.csv, result JSON/CSV files, figures
run_all.sh     reproduces every number, table and figure in order
```

| File (in `src/`) | Part of the paper |
|---|---|
| `common.py` | Shared code: settings, cohort rules, windows, forecast points, the model, metrics, bootstrap |
| `cohort.py` | Section III, Table I: windows, cohort and onset counts |
| `model_performance.py` | Tables III-IV, Sections V-A and V-B: main results against persistence and base rate |
| `stress_dynamics.py` | Fig. 3c, Sections V-C, V-D, V-F: recurrence, relapse features, time-to-onset |
| `alerts.py` | Table V, Section V-E: alerts at matched recall, training thresholds, alert rules, calibration |
| `robustness.py` | Section VI: robustness analyses |
| `who_vs_when.py` | Section VII-B: participants vs participant-days |
| `figures.py` | Figs. 1, 3 and 4, drawn from the saved results |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Results were produced with Python 3.12.3 and the versions pinned in `requirements.txt`.
Other library versions can change numbers in the third decimal.

## Reproduce the paper

1. Place `Activity_Stress_data_N46.csv` in `data/` (see `data/README.md`).
2. Run everything (about 30-45 minutes on a laptop CPU):

```bash
./run_all.sh
```

Each file can also be run on its own from `src/` (after `cohort.py`), either whole or one step at a time,
for example `python3 alerts.py` or `python3 alerts.py table_v`.

## Where each result comes from

Section, table and figure numbers follow the submitted manuscript. Steps are functions in each file.

| Paper item | File and step | Output (in `outputs/`) |
|---|---|---|
| Inclusion steps, 22,202 windows | `cohort.py` `build_windows` | `windows.csv`, `cohort_audit.csv` |
| Table I; sample description (Sec. III-A) | `cohort.py` `cohort_table` | `cohort_table.json` |
| Stress windows, transitions, onset counts (Sec. III-C) | `cohort.py` `dataset_counts` | printed |
| Table III A, pooled rows; calibration; horizons (Sec. V-F); Supp. Fig. S1 | `model_performance.py` `headline_results` | `clean_results.json` |
| Table III B, participant-macro metrics | `model_performance.py` `macro_metrics` | `macro_full.json` |
| Table III A/B, Multisource model | `model_performance.py` `multisource`, `multisource_macro` | `full_model.json`, `full_model_macro6.json` |
| Table IV; fold means; autocorrelation (Sec. V-A); relapse statistics | `model_performance.py` `inputs_and_model_classes` | `final_numbers.json` |
| Fig. 3c: recurrence by duration of calm (Sec. V-C) | `stress_dynamics.py` `recurrence_by_calm` | `calm_recurrence.json`, `figures_bold/fig_calm_recurrence.png` |
| Additive model, relapse features (Sec. V-D) | `stress_dynamics.py` `relapse_features` | `relapse_gam.json` |
| Time-to-onset regression, Cox model (Sec. V-F) | `stress_dynamics.py` `timing_models` | `tto_cox.json` |
| Table V: model vs persistence at matched recall, lead times | `alerts.py` `table_v` | `practical_comparison.json` |
| Table V check with thresholds set on training participants (Sec. V-E) | `alerts.py` `table_v_training_thresholds` | `practical_comparison_trainthr.json` |
| Alternative alert rules (Sec. V-E); hysteresis precision (Sec. VI-A) | `alerts.py` `alert_rules`, `alert_rules_hysteresis` | `alert_policy_*.json` |
| Calibration slope and intercept (Sec. V-E) | `alerts.py` `calibration` | `leadtime_calibration.json` |
| Persistence and AR(1) comparisons; hysteresis rule (Secs. V-A, VI-A) | `robustness.py` `baselines_and_hysteresis` | `robustness_comparisons.csv`, `robustness_models.csv` |
| Stress thresholds 0.75 / 1.25 (Sec. VI-A) | `robustness.py` `stress_thresholds` | `reviewer_threshold.json` |
| Non-overlapping points; transfer between professions (Sec. VI-C) | `robustness.py` `non_overlapping_points`, `transfer_between_professions` | `reviewer_overlap.json`, `reviewer_transfer.json` |
| Fold-assignment stability; within-participant training (Sec. VI-B) | `robustness.py` `fold_assignments`, `within_participant_training` | `fold_robustness.json`, `within_person.json` |
| Additional check, not reported: nested elastic-net tuning | `robustness.py` `nested_elasticnet_check` | `nested_elasticnet_check.json` |
| Participants vs participant-days decomposition (Sec. VII-B) | `who_vs_when.py` | `who_when.json` |
| Fig. 4d: precision vs alerts per day | `figures.py` `fig4d_practical_comparison` | `figures_bold/fig3d_practical_comparison.png` |
| Figs. 1, 3a-b, 4a-b | `figures.py` `figs_1_3_4ab` | `figures_bold/` |
| Fig. 4c: calibration | `figures.py` `fig4c_calibration` | `figures_bold/fig3c_calibration.png` |

Fig. 2 (the forecasting question) and Supplementary Fig. S1 are drawn directly in LaTeX from the numbers above.

Two outputs come from earlier drafts and are not used in the paper: the alert lead-time values in
`leadtime_calibration.json` and the panel `figures_bold/fig3d_leadtime.png`. Both count any alert in the
30 minutes before an onset; the paper's lead times count only alerts whose 10-minute horizon contains the
onset (Table V, `alerts.py` `table_v`).

The nested elastic-net check uses a solver whose last digits can vary between runs (e.g. 0.7595 vs 0.7596).

## Key definitions (as in the paper)

| Term | Definition |
|---|---|
| Window | Five-minute interval for which Kubios HRV computes the SNS index |
| Stress window | SNS index > 1.0 (the dataset's stress label) |
| Calm period | At least three consecutive non-stress windows (15 min) without a gap |
| Forecast point | A non-stress window that ends a calm period of at least 15 minutes |
| Stress episode / onset | At least two consecutive stress windows (10 min) / its first window |
| Persistence baseline | Forecast that uses only the current SNS level |

All features use past data only, and all evaluation is participant-separated (5-fold GroupKFold).

## Citation

See `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`).
