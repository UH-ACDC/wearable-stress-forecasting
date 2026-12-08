# The Storm After the Calm

Data and code for **"The Storm After the Calm: Forecasting Sympathetic Stress Onset from Wearable Data in Frontline Leaders"**
by Faustina Mley Nartey, Corinna Rott and Ioannis Pavlidis (submitted to the *IEEE Journal of Biomedical and Health Informatics*).

This repository contains the de-identified, analysis-ready data and the code that reproduce every number,
table and figure in the paper.

## The study in brief

Wearables usually report stress once it has begun. Timely support needs a warning while a person is still calm.
We asked whether the onset of a physiological stress episode can be forecast minutes ahead in daily life.

- **Participants:** 47 frontline leaders (14 emergency health workers, 33 special police officers), monitored for
  up to four days: two ordinary working days, a critical-mission day and a non-working day.
- **Question:** after at least 15 minutes of calm, will a stress episode (at least 10 minutes with the Kubios SNS index
  above 1.0) start within the next 10 minutes?
- **Model:** the *SNS-Trajectory model*, a logistic regression on four features of the SNS index, tested on
  participants it never saw, against the base rate and a *persistence baseline* (the current SNS level alone).

**Main results**

| | Pooled AUPRC |
|---|---|
| Base rate | 0.055 |
| Persistence baseline | 0.190 |
| SNS-Trajectory model | **0.215** (gain over persistence +0.025, 95% CI 0.004 to 0.047) |

- The gain holds when forecast points from all participants are ranked together, mostly by identifying higher-risk
  participant-days; within a participant, the current SNS level times onsets as well as any model tested.
- At matched recall, the model's alerts are slightly more precise than persistence's (29% vs 24% followed by an
  episode at 30% recall) while anticipating as many episodes.
- The probability of a new episode within 10 minutes falls from 22% after 5 minutes of calm to about 2% after two hours.

## Data

The data are **STREL II**, an expansion of the STREL dataset from 24 to 47 participants, recorded with the same
protocol (Rott et al., "STREL – Naturalistic Dataset and Methods for Studying Mental Stress and Relaxation Patterns
in Critical Leading Roles," *IEEE Transactions on Affective Computing*, 17(1), 334–347, 2026,
[doi:10.1109/TAFFC.2025.3616270](https://doi.org/10.1109/TAFFC.2025.3616270); original dataset at
[osf.io/qshv7](https://osf.io/qshv7/)).

- `data/STREL_II_windows.csv`: one row per five-minute window (34,310 rows, 27 columns): Kubios HRV indices, heart
  rate, movement, the SNS stress label, experimenter-verified activity labels, and participant traits.
- Stress labels follow the SNS-based method of STREL: a window is a stress window when its SNS index exceeds 1.0.
- Activity labels are ground truth from the STREL protocol: assigned by the experimenter from daily debriefings and
  verified against GPS location and movement signals.
- **De-identified:** participant codes are pseudonymous, and only the variables the
  analysis uses are included. See [`data/README.md`](data/README.md) for the column dictionary and details.

The study was approved by the Ethical Review Committee Inner City faculties (ERCIC), Maastricht University
(Application No. ERCIC_535_24_02_2024_Segers); all participants gave written informed consent.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

The full run takes about 30–45 minutes on a laptop CPU and writes every result and figure to `outputs/`.
Results were produced with Python 3.13 and the library versions pinned in `requirements.txt`; other versions can
change numbers in the third decimal.

Each file can also be run on its own from `src/` (after `cohort.py`), whole or one step at a time, for example
`python3 alerts.py` or `python3 alerts.py table_v`.

## Repository layout

```
data/          STREL_II_windows.csv and its column dictionary
src/           the analysis code, one file per part of the paper
run_all.sh     reproduces every number, table and figure in order
outputs/       created by the code (not tracked)
```

| File (in `src/`) | Part of the paper |
|---|---|
| `common.py` | Shared code: cohort rules, windows, forecast points, the model, metrics, bootstrap |
| `cohort.py` | Section III, Table I: windows, cohort and onset counts |
| `model_performance.py` | Tables III–IV, Sections V-A and V-B: main results against persistence and base rate |
| `stress_dynamics.py` | Fig. 3c, Sections V-C, V-D, V-F: recurrence, relapse features, time-to-onset |
| `alerts.py` | Table V, Section V-E: alerts at matched recall, training thresholds, alert rules, calibration |
| `robustness.py` | Section VI: robustness analyses |
| `who_vs_when.py` | Section VII-B: participants vs participant-days |
| `figures.py` | Figs. 1, 3 and 4, drawn from the saved results |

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
| Calibration slope and intercept (Sec. V-E) | `alerts.py` `calibration` | `calibration.json` |
| Persistence and AR(1) comparisons; hysteresis rule (Secs. V-A, VI-A) | `robustness.py` `baselines_and_hysteresis` | `robustness_comparisons.csv`, `robustness_models.csv` |
| Stress thresholds 0.75 / 1.25 (Sec. VI-A) | `robustness.py` `stress_thresholds` | `reviewer_threshold.json` |
| Non-overlapping points; transfer between professions (Sec. VI-C) | `robustness.py` `non_overlapping_points`, `transfer_between_professions` | `reviewer_overlap.json`, `reviewer_transfer.json` |
| Fold-assignment stability; within-participant training (Sec. VI-B) | `robustness.py` `fold_assignments`, `within_participant_training` | `fold_robustness.json`, `within_person.json` |
| Participants vs participant-days decomposition (Sec. VII-B) | `who_vs_when.py` | `who_when.json` |
| Fig. 4d: precision vs alerts per day | `figures.py` `fig4d_practical_comparison` | `figures_bold/fig3d_practical_comparison.png` |
| Figs. 1, 3a–b, 4a–b | `figures.py` `figs_1_3_4ab` | `figures_bold/` |
| Fig. 4c: calibration | `figures.py` `fig4c_calibration` | `figures_bold/fig3c_calibration.png` |

Fig. 2 (the forecasting question) and Supplementary Fig. S1 are drawn in LaTeX from the numbers above.

## Key definitions

| Term | Definition |
|---|---|
| Window | Five-minute interval for which Kubios HRV computes the SNS index |
| Stress window | SNS index > 1.0 |
| Calm period | At least three consecutive non-stress windows (15 min) without a gap |
| Forecast point | A non-stress window that ends a calm period of at least 15 minutes |
| Stress episode / onset | At least two consecutive stress windows (10 min) / its first window |
| Persistence baseline | A forecast that uses only the current SNS level |

All features use past data only, and all evaluation is participant-separated (5-fold GroupKFold).

## Citation and license

Please cite the paper (see [`CITATION.cff`](CITATION.cff)) and, for the data, also the STREL paper above.
The code is released under the MIT License (see [`LICENSE`](LICENSE)); the data are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Contact: Ioannis Pavlidis (ipavlidis@uh.edu), Affective and Data Computing Laboratory, University of Houston.
