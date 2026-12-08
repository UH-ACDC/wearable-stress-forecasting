"""Tables III and IV, Sections V-A and V-B: how well onset within 10 minutes is predicted on
held-out participants, against the persistence baseline and the base rate.
Run: python3 model_performance.py
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import warnings
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score as ap, brier_score_loss, roc_auc_score, roc_auc_score as auc)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers
from types import SimpleNamespace


def headline_results():
    """Headline numbers with leak-free (past-only) person z-scores
(past-only expanding mean/SD for SNS and HR). Standard episode rule (> 1.0).
Writes outputs/clean_results.json.

Run: python3 model_performance.py headline_results   (after cohort.py; about 2-3 min)
    """
    def main():
        w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
        w0["dt"] = pd.to_datetime(w0["dt"])
        w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
        R = {}

        # ---- primary setup
        w, d = build(w0)
        y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
        R["n"], R["pos"], R["people"] = int(len(y)), round(float(y.mean()), 4), int(len(np.unique(g)))
        S = {"persist": d["SNSindex"].to_numpy()}
        _, S["ar1_person"] = rc.ar_scores(w, d, None)
        S["logit_lags6_only"] = oof(d, LAGS)
        S["logit_sns"] = oof(d, SNS)
        S["logit_full"] = oof(d, SNS + COV)
        S["logit_lags6_cov"] = oof(d, LAGS + ["sns_delta_15min", "sns_z_past", "streak"] + COV)
        S["logit_no_sns"] = oof(d, COV + ["streak"])
        S["rf"] = oof(d, SNS + COV, lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=20, class_weight="balanced_subsample",
            random_state=rc.SEED, n_jobs=-1))
        S["gbm"] = oof(d, SNS + COV, lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=rc.SEED))
        S["hgb"] = oof(d, SNS + COV, lambda: HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0,
            random_state=rc.SEED))
        R["models"] = {k: {"auprc": round(ap(y, v), 3), "auroc": round(roc_auc_score(y, v), 3)} for k, v in S.items()}
        R["ci"] = {
            "sns_vs_persist": ci(y, g, S["logit_sns"], S["persist"]),
            "full_vs_persist": ci(y, g, S["logit_full"], S["persist"]),
            "full_vs_sns": ci(y, g, S["logit_full"], S["logit_sns"]),
            "sns_vs_ar1": ci(y, g, S["logit_sns"], S["ar1_person"]),
            "ar1_vs_persist": ci(y, g, S["ar1_person"], S["persist"]),
        }
        p = S["logit_sns"]

        # ---- operating points (primary = SNS-only logistic)
        ops = []
        for r in (0.2, 0.3, 0.4, 0.5):
            thr = np.quantile(p[y == 1], 1 - r)
            al = p >= thr
            ops.append({"recall": r, "precision": round(float(y[al].mean()), 3),
                        "alert_rate": round(float(al.mean()), 4), "alerts_per_hr": round(float(al.mean() * 12), 2)})
        R["ops"] = ops

        # ---- calibration (nested isotonic)
        X = d[SNS].to_numpy(float)
        cal = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            inner = np.zeros(len(tr))
            for itr, ite in GroupKFold(4).split(X[tr], y[tr], g[tr]):
                inner[ite] = logit().fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(inner, y[tr])
            cal[te] = iso.predict(p[te])
        R["calib"] = {"brier_raw": round(brier_score_loss(y, p), 3), "brier_iso": round(brier_score_loss(y, cal), 3),
                      "auprc_iso": round(ap(y, cal), 3)}

        # ---- per person
        pp = []
        for pid in np.unique(g):
            m = g == pid
            if 0 < y[m].sum() < m.sum():
                pp.append(ap(y[m], p[m]))
        pp = np.array(pp)
        R["person"] = {"n": int(len(pp)), "median": round(float(np.median(pp)), 3),
                       "q1": round(float(np.quantile(pp, .25)), 3), "q3": round(float(np.quantile(pp, .75)), 3)}

        # ---- scenarios (skill relative to chance)
        act = d["Activity_ML4"].astype(str)
        sl = {"Work": act == "Work", "Non-work": ~act.isin(["Work", "Driving"]), "Driving": act == "Driving",
              "SP": d["Profession"] == "SP", "HP": d["Profession"] == "HP",
              "Weekday": d["dt"].dt.dayofweek < 5, "Weekend": d["dt"].dt.dayofweek >= 5}
        R["scenarios"] = {}
        for k, m in sl.items():
            m = m.to_numpy()
            R["scenarios"][k] = {"n": int(m.sum()), "pos": round(float(y[m].mean()), 3),
                                 "auprc": round(ap(y[m], p[m]), 3), "ratio": round(ap(y[m], p[m]) / y[m].mean(), 2)}

        # ---- horizons
        R["horizons"] = []
        for mins in (5, 10, 15, 30, 60):
            _, dh = build(w0, horizon_windows=mins // 5)
            yh = dh["target"].to_numpy()
            R["horizons"].append({"min": mins, "pos": round(float(yh.mean()), 3),
                                  "auprc": round(ap(yh, oof(dh, SNS)), 3),
                                  "persist": round(ap(yh, dh["SNSindex"]), 3)})

        # ---- sensitivity: calm streak x horizon (lift of SNS logistic over persistence)
        R["sens"] = []
        for st in (1, 2, 3, 4, 6):
            for mins in (5, 10, 15):
                _, ds = build(w0, horizon_windows=mins // 5, min_streak=st)
                ys = ds["target"].to_numpy()
                a, b = ap(ys, oof(ds, SNS)), ap(ys, ds["SNSindex"])
                R["sens"].append({"calm_min": st * 5, "h": mins, "n": int(len(ys)), "auprc": round(a, 3),
                                  "lift": round(a - b, 3)})
        R["enter"] = []
        for en in (1, 2, 3):
            _, de = build(w0, enter=en)
            ye = de["target"].to_numpy()
            a, b = ap(ye, oof(de, SNS)), ap(ye, de["SNSindex"])
            R["enter"].append({"enter_min": en * 5, "pos": round(float(ye.mean()), 3), "auprc": round(a, 3),
                               "lift": round(a - b, 3)})
        rc.H, rc.ENTER, rc.MIN_STREAK = 2, 2, 3

        (rc.OUT / "clean_results.json").write_text(json.dumps(R, indent=1))
        print(json.dumps(R, indent=1))
    main()


def macro_metrics():
    """Table III B: participant-macro metric table (AUC, AUPRC, balanced accuracy, sensitivity,
specificity, Brier; 95% CIs from 2,000 participant resamples), as in the companion monitoring study.
Thresholds chosen on training participants only (maximize macro balanced accuracy).
Rows: the SNS-Trajectory model (as trained), the SNS-Trajectory model calibrated (nested isotonic, training participants only),
extended physiology set, persistence, base rate.
Run: python3 model_performance.py macro_metrics -> outputs/macro_full.json
    """
    warnings.filterwarnings("ignore")

    PHYS = ["RR", "PNSindex", "SNSindex", "Stressindex", "HR_Normalized", "HR_Baseline"]
    w, d = pp.data()
    for c in PHYS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
    folds = list(GroupKFold(5).split(d, y, g))
    mk = lambda: Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                           ("c", LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))])

    def oof(cols, calibrate=False):
        X = d[cols].to_numpy(float); o = np.zeros(len(y))
        for tr, te in folds:
            m = mk().fit(X[tr], y[tr]); s = m.predict_proba(X[te])[:, 1]
            if calibrate:
                inner = np.zeros(len(tr))
                for a, b in GroupKFold(4).split(X[tr], y[tr], g[tr]):
                    inner[b] = mk().fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])[:, 1]
                s = IsotonicRegression(out_of_bounds="clip").fit(inner, y[tr]).predict(s)
            o[te] = s
        return o

    S = {"Our model (logistic, SNS)": (oof(pp.SNS), True),
         "Our model, calibrated": (oof(pp.SNS, True), True),
         "Extended physiology set": (oof(PHYS), True),
         "Persistence": (d["SNSindex"].to_numpy(float), False)}
    rng = np.random.default_rng(2026)
    R = {}
    for k, (s, prob) in S.items():
        thr = np.zeros(len(y))
        for tr, te in folds:
            thr[te] = pp.choose_threshold(s[tr], y[tr], g[tr])
        R[k] = pp.summarize(pp.per_participant(y, s, thr, g, prob=prob), rng)
    base = np.zeros(len(y))
    for tr, te in folds:
        base[te] = y[tr].mean()
    R["Base rate"] = pp.summarize(pp.per_participant(y, base, np.full(len(y), 0.5), g), rng)
    (rc.OUT / "macro_full.json").write_text(json.dumps(R, indent=1))
    for k, v in R.items():
        print(f"{k:28s}", {m: (x["mean"], x["ci"]) for m, x in v.items()})


def multisource():
    """Multisource model (Table III), built like the "Full" forecasting model of the companion monitoring study:
  stress-state info  -> calm-streak length (current and 5-min-earlier labels are always
                        non-stress at our calm decision points, so they carry no information)
  current physiology -> RR, PNS index, SNS index, stress index, normalized HR, HR baseline
  numeric context    -> age, BMI, Big Five (neuroticism, extraversion, openness, agreeableness,
                        conscientiousness)
  categorical context-> study-day type (WD1/WD2/CD/ND), AM/PM, activity class
  (gender excluded, as in the companion study)
Variant "Full + our SNS features" adds our 15-min SNS change and person-relative SNS z-score.
Same training as the SNS-Trajectory model (pooled, class-balanced L2 logistic, C = 0.1), training-only
imputation/encoding/scaling. Pooled and participant-macro metrics vs persistence and base rate.
Run: python3 model_performance.py multisource -> outputs/full_model.json
    """
    warnings.filterwarnings("ignore")

    PHYS = ["RR", "PNSindex", "SNSindex", "Stressindex", "HR_Normalized", "HR_Baseline"]
    CTX_NUM = ["Age", "BMI", "Neuroticism", "Extraversion", "Openness", "Agreeableness", "Conscientiousness"]
    CTX_CAT = ["Day", "Period", "Activity_ML4"]
    STATE = ["streak"]
    FULL_NUM = STATE + PHYS + CTX_NUM
    FULLPLUS_NUM = FULL_NUM + ["sns_delta_15min", "sns_z_past"]

    w, d = pp.data()
    for c in PHYS + CTX_NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
    folds = list(GroupKFold(5).split(d, y, g))

    def model(num):
        pre = ColumnTransformer([
            ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
            ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), CTX_CAT)])
        return Pipeline([("pre", pre), ("c", LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))])

    def oof_full(num):
        o = np.zeros(len(y))
        for tr, te in folds:
            o[te] = model(num).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[te])[:, 1]
        return o

    rng = np.random.default_rng(2026)
    thr = np.zeros(len(y))
    per = pp.per_participant(y, d["SNSindex"].to_numpy(float), thr, g, prob=False)
    S = {"Our model (SNS features)": oof(d, pp.SNS),
         "Multisource": oof_full(FULL_NUM),
         "Full + our SNS features": oof_full(FULLPLUS_NUM),
         "Persistence": d["SNSindex"].to_numpy(float)}
    R = {}
    P = np.unique(g); idx = {q: np.where(g == q)[0] for q in P}
    for k, s in S.items():
        rows = pp.per_participant(y, s, thr, g, prob=False)
        r = {"pooled_auprc": round(ap(y, s), 3), "pooled_auroc": round(auc(y, s), 3),
             "macro_auc": round(pp.macro(rows, "auc"), 3), "macro_auprc": round(pp.macro(rows, "auprc"), 3)}
        if k != "Persistence":
            D = [ap(y[b], s[b]) - ap(y[b], S["Persistence"][b]) for b in
                 (np.concatenate([idx[q] for q in rng.choice(P, len(P))]) for _ in range(1000))]
            r["pooled_auprc_vs_persistence"] = [round(float(np.mean(D)), 3)] + [round(float(v), 3) for v in np.percentile(D, [2.5, 97.5])]
            r["macro_vs_persistence"] = {m: pp.paired(rows, per, m, rng) for m in ("auc", "auprc")}
        R[k] = r
        print(k, json.dumps(r), flush=True)
    R["Base rate"] = {"pooled_auprc": round(float(y.mean()), 3), "pooled_auroc": 0.5, "macro_auc": 0.5,
                      "macro_auprc": round(float(np.mean([y[idx[q]].mean() for q in P if y[idx[q]].sum() > 0])), 3)}
    print("Base rate", R["Base rate"])
    (rc.OUT / "full_model.json").write_text(json.dumps(R, indent=1))
    return SimpleNamespace(y=y, g=g, folds=folds, oof_full=oof_full, FULL_NUM=FULL_NUM)


def multisource_macro():
    """Table 3B, Multisource model row: six participant-macro metrics with 95% participant-bootstrap CIs.
Run: python3 model_performance.py multisource_macro   -> outputs/full_model_macro6.json
    """
    fm = multisource()
    y, g, folds = fm.y, fm.g, fm.folds
    rng = np.random.default_rng(2026)
    s = fm.oof_full(fm.FULL_NUM); thr = np.zeros(len(y))
    for tr, te in folds:
        thr[te] = pp.choose_threshold(s[tr], y[tr], g[tr])
    R = pp.summarize(pp.per_participant(y, s, thr, g), rng)
    (pp.rc.OUT / "full_model_macro6.json").write_text(json.dumps(R, indent=1))
    print({k: (v["mean"], v["ci"]) for k, v in R.items()})


def inputs_and_model_classes():
    """Remaining paper numbers on the final 47-participant data (one place, one run).
    """
    warnings.filterwarnings("ignore")

    R = {}
    w, d = pp.data()
    d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
    w2 = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    grp = w2.groupby("Participant")["SNSindex"]
    LAGS = [f"sns_lag{k}" for k in range(6)]
    for k in range(6): w2[f"sns_lag{k}"] = grp.shift(k)
    d = d.merge(w2[["Participant", "dt"] + LAGS], on=["Participant", "dt"], how="left")
    y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
    folds = list(GroupKFold(5).split(d, y, g))
    rng = np.random.default_rng(2026); thr0 = np.zeros(len(y))
    s = d["SNSindex"].to_numpy(float)
    per = pp.per_participant(y, s, thr0, g, prob=False)
    HR = ["HR", "hr_delta_15min", "hr_z_past"]; ACT = ["Cadence", "Speed", "is_work", "is_driving", "hour_sin", "hour_cos"]
    rf = lambda: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    hgb = lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=250, min_samples_leaf=40, l2_regularization=1.0, random_state=42)
    S = {"ours": oof(d, pp.SNS)}
    # ablation (inputs) and model classes
    cfg = {"raw_lags": (LAGS, None), "sns_hr": (pp.SNS + HR, None), "sns_act": (pp.SNS + ACT, None),
           "sns_all": (pp.SNS + HR + ACT, None), "no_sns": (HR + ACT + ["streak"], None),
           "rf_sns": (pp.SNS, rf), "rf_all": (pp.SNS + HR + ACT, rf), "hgb_sns": (pp.SNS, hgb), "hgb_all": (pp.SNS + HR + ACT, hgb)}
    for k, (cols, f) in cfg.items():
        S[k] = oof(d, cols) if f is None else oof(d, cols, f)
    _, S["ar1"] = rc.ar_scores(w, d, None)
    R["models"] = {}
    for k, p in S.items():
        rows = pp.per_participant(y, p, thr0, g, prob=False)
        R["models"][k] = {"pooled_auprc": round(ap(y, p), 3), "pooled_auroc": round(auc(y, p), 3),
                          "macro_auprc": round(pp.macro(rows, "auprc"), 3), "macro_auc": round(pp.macro(rows, "auc"), 3)}
    rows_raw = pp.per_participant(y, S["raw_lags"], thr0, g, prob=False)
    R["raw_vs_persist_macro_auc"] = pp.paired(rows_raw, per, "auc", rng)
    # pooled AUROC difference CI, fold means
    P = np.unique(g); idx = {q: np.where(g == q)[0] for q in P}
    D = [auc(y[b], S["ours"][b]) - auc(y[b], s[b]) for b in (np.concatenate([idx[q] for q in rng.choice(P, len(P))]) for _ in range(1000))]
    R["pooled_auroc_diff"] = [round(float(np.mean(D)), 3)] + [round(float(v), 3) for v in np.percentile(D, [2.5, 97.5])]
    fa = [(ap(y[te], S["ours"][te]), ap(y[te], s[te])) for _, te in folds]
    R["fold_auprc"] = {"ours": [round(float(np.mean([a for a, _ in fa])), 3), round(float(np.std([a for a, _ in fa], ddof=1)), 3)],
                       "persist": [round(float(np.mean([b for _, b in fa])), 3), round(float(np.std([b for _, b in fa], ddof=1)), 3)]}
    # guardrail
    ro = pp.per_participant(y, S["ours"], thr0, g, prob=False)
    pos = {q: y[idx[q]].sum() for q in P}
    keep = [q for q in P if pos[q] >= 5 and (len(idx[q]) - pos[q]) >= 5]
    G = {}
    for m in ("auprc", "auc"):
        a = np.array([ro[q][m] for q in keep]); b = np.array([per[q][m] for q in keep])
        G[m] = {"n": len(keep), "ours_median_iqr": [round(float(np.median(a)), 3)] + [round(float(v), 3) for v in np.percentile(a, [25, 75])],
                "persist_median_iqr": [round(float(np.median(b)), 3)] + [round(float(v), 3) for v in np.percentile(b, [25, 75])],
                "pct_ours_above": round(float((a > b).mean() * 100))}
    R["guardrail_5pos_5neg"] = G
    # horizons AUROC
    R["horizons_auroc"] = []
    for mins in (5, 10, 15, 30, 60):
        rc.H = mins // 5; dh = rc.decision_points(rc.rebuild(w, None)); rc.H = 2
        yh = dh["target"].to_numpy(); ph = oof(dh, pp.SNS)
        R["horizons_auroc"].append({"min": mins, "ours": round(auc(yh, ph), 3), "persist": round(auc(yh, dh["SNSindex"]), 3)})
    # SNS-HR within-person r; trajectory and recent stress
    r = [np.corrcoef(q["SNSindex"], q["HR"])[0, 1] for _, q in w2.dropna(subset=["SNSindex", "HR"]).groupby("Participant") if len(q) > 20]
    R["sns_hr_r_median"] = round(float(np.median(r)), 2)
    recent = {1: [], 0: []}; traj = {1: [], 0: []}
    for pid, q in w2.groupby("Participant"):
        t = q.dt.to_numpy(); st = q.state.to_numpy(); sv = q.SNSindex.to_numpy()
        for tt, yy in zip(d.loc[d.Participant == pid, "dt"].to_numpy(), d.loc[d.Participant == pid, "target"]):
            m = (t < tt) & (t >= tt - np.timedelta64(60, "m")); recent[int(yy)].append(st[m].any())
    dd = d.copy()
    lagcols = {}
    for k in range(12): w2[f"L{k}"] = grp.shift(k)
    dd = dd.merge(w2[["Participant", "dt"] + [f"L{k}" for k in range(12)]], on=["Participant", "dt"], how="left")
    for yy in (1, 0):
        M = dd.loc[dd.target == yy, [f"L{k}" for k in range(12)]].to_numpy(float)
        traj[yy] = [round(float(np.nanmean(M[:, k])), 3) for k in (11, 1, 0)]   # -55 min, -5 min, now
    R["recent_stress_pct"] = {"onset": round(float(np.mean(recent[1]) * 100)), "no_onset": round(float(np.mean(recent[0]) * 100))}
    R["trajectory_-55_-5_0"] = traj
    # autocorrelation (per person, lag 1 and 3, all windows)
    def acf(x, k):
        x = pd.Series(x).dropna().to_numpy()
        return np.corrcoef(x[:-k], x[k:])[0, 1] if len(x) > k + 5 else np.nan
    a1 = [acf(q.SNSindex.to_numpy(), 1) for _, q in w2.groupby("Participant")]
    a3 = [acf(q.SNSindex.to_numpy(), 3) for _, q in w2.groupby("Participant")]
    R["acf_median_lag1_lag3"] = [round(float(np.nanmedian(a1)), 2), round(float(np.nanmedian(a3)), 2)]
    # episodes: median duration; eligible calm hours per participant-day
    durs = []
    for _, q in w2.groupby("Participant"):
        st = q.state.to_numpy(); gp = q.gap_min.to_numpy(); i = 0
        while i < len(st):
            if st[i] != 1: i += 1; continue
            j = i + 1
            while j < len(st) and st[j] == 1 and gp[j] <= 10: j += 1
            if j - i >= 2: durs.append((j - i) * 5)
            i = j
    R["episode_median_min"] = float(np.median(durs)); R["n_episodes"] = len(durs)
    pdays = w2.groupby("Participant").Day.nunique().sum()
    R["calm_hours_per_day"] = round(len(d) * 5 / 60 / pdays, 2); R["person_days"] = int(pdays)
    (rc.OUT / "final_numbers.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))



STEPS = ['headline_results', 'macro_metrics', 'multisource', 'multisource_macro', 'inputs_and_model_classes']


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
