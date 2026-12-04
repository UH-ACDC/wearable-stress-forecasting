"""Section III: the cohort, Table I, and window and onset counts.
Run: python3 cohort.py
"""
from __future__ import annotations

import json
import pandas as pd
import numpy as np

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers


def build_windows():
    """Step 1: build the analysis windows from the raw dataset.
    Reads  data/Activity_Stress_data_N46.csv (see data/README.md)
    Writes outputs/windows.csv (22,202 five-minute windows, 47 participants) and
           outputs/cohort_audit.csv (window counts after each inclusion step).
    """
    OUT.mkdir(parents=True, exist_ok=True)
    _, audit = load_aligned_cohort(CSV_PATH, track_steps=True)
    audit.to_csv(OUT / "cohort_audit.csv", index=False)
    print(audit.to_string(index=False))
    w = common.build_windows()
    w.to_csv(OUT / "windows.csv", index=False)
    print(f"windows.csv: {len(w):,} windows, {w.Participant.nunique()} participants")


def cohort_table():
    """Table 1 (cohort summary) and the sample description in Section 3.1.
Run: python3 cohort_table.py   -> outputs/cohort_table.json
    """
    w = pd.read_csv(OUT / "windows.csv", low_memory=False)
    p = w.groupby("Participant").agg(group=("Profession", "first"), age=("Age", "first"),
                                     bmi=("BMI", "first"), sex=("Gender", "first"), days=("Day", "nunique"))
    R = {}
    for name, sel in (("HP", p.group == "HP"), ("SP", p.group == "SP"), ("All", slice(None))):
        pp = p[sel]; ww = w if name == "All" else w[w.Profession == name]
        R[name] = {"participants": int(len(pp)), "windows": int(len(ww)),
                   "share_stress": round(float((ww.sns_stress == 1).mean()), 3),
                   "age_mean": round(float(pp.age.mean()), 1), "bmi_mean": round(float(pp.bmi.mean()), 1),
                   "female": int((pp.sex == "F").sum()), "male": int((pp.sex == "M").sum())}
    R["All"].update({"age_sd": round(float(p.age.std()), 1), "age_range": [int(p.age.min()), int(p.age.max())],
                     "bmi_sd": round(float(p.bmi.std()), 1),
                     "recording_days": {int(k): int(v) for k, v in p.days.value_counts().sort_index().items()},
                     "hours_per_recording_day": round(len(w) * 5 / 60 / int(p.days.sum()), 1)})
    (OUT / "cohort_table.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


def dataset_counts():
    """Dataset facts (Section III), checked against the values reported for the same dataset in the companion monitoring study (run on the final 47-participant windows.csv).
Prints, side by side with those reference values:
  participants, five-minute epochs, stress epochs (%), recording days per participant,
  activity mix, directly observed NS->S transitions (transition rule of the companion study),
  our episode onsets (>=2 consecutive stress windows), how many NS->S transitions are
  episode onsets after >=15 min calm, and the decision-point sample.
Run: python3 dataset_reconcile.py
    """
    REFERENCE = {"participants": 47, "epochs": 22202, "stress_epochs": 10069, "stress_pct": 45.4,
               "ns_s_onsets": 1044, "baseline_days": "44 x 4 days, 3 x 3 days", "male/female": "38/9"}
    w = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
    w["dt"] = pd.to_datetime(w["dt"]); w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    g = w.groupby("Participant")
    prev_dt, prev_s = g.dt.shift(1), g.sns_stress.shift(1)
    ns_s = (w.sns_stress == 1) & (prev_s == 0) & ((w.dt - prev_dt) == pd.Timedelta("5min")) & (w.dt.dt.date == prev_dt.dt.date)
    wr = rc.rebuild(w, None).sort_values(["Participant", "dt"]).reset_index(drop=True)
    # our onsets: first window of a run of >=2 stress windows (gap <= 10 min)
    on = np.zeros(len(wr), bool)
    for _, idx in wr.groupby("Participant").groups.items():
        idx = np.asarray(idx); st = wr.loc[idx, "state"].to_numpy(); gp = wr.loc[idx, "gap_min"].to_numpy()
        i = 0
        while i < len(idx):
            if st[i] != 1: i += 1; continue
            j = i + 1
            while j < len(idx) and st[j] == 1 and gp[j] <= 10: j += 1
            if j - i >= 2: on[idx[i]] = True
            i = j
    prev_streak = wr.groupby("Participant").streak.shift(1).fillna(0)
    on_after_calm = on & (prev_streak >= 3)
    _, d = pp.data()
    sex = w.groupby("Participant").Gender.first().value_counts().to_dict() if "Gender" in w else {}
    ours = {"participants": w.Participant.nunique(), "epochs": len(w), "stress_epochs": int((w.sns_stress == 1).sum()),
            "stress_pct": round((w.sns_stress == 1).mean() * 100, 1), "ns_s_onsets": int(ns_s.sum()),
            "recording_days": g.Day.nunique().value_counts().sort_index().to_dict(), "sex": sex,
            "activity": w.Activity_ML4.value_counts().to_dict(), "PA_activity": w.PA_Activity.value_counts().to_dict(),
            "episode_onsets_ge10min": int(on.sum()), "episode_onsets_after_15min_calm": int(on_after_calm.sum()),
            "decision_points": len(d), "decision_participants": d.Participant.nunique(),
            "positives_10min": int(d.target.sum())}
    print("REFERENCE:", REFERENCE); print("OURS   :", ours)



STEPS = ['build_windows', 'cohort_table', 'dataset_counts']


def main(names=None):
    """Run every step in order, or only the named ones: python3 <file> step1 step2"""
    import matplotlib
    for name in names or STEPS:
        print(f"\n=== {name} ===", flush=True)
        with matplotlib.rc_context():
            globals()[name]()


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
