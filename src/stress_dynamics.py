"""Sections V-C, V-D and V-F: what happens around stress onsets. Recurrence by duration of calm
(Fig. 3c), relapse features and the additive model, and time-to-onset and Cox models.
Run: python3 stress_dynamics.py
"""
from __future__ import annotations

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score as ap, roc_auc_score as auc, mean_absolute_error, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers
import matplotlib
matplotlib.use("Agg")


def recurrence_by_calm():
    """Recurrence of sympathetic activation: observed probability of a new stress episode within the
next 10 minutes as a function of how long the current calm stretch has lasted.

Every non-stress window is used. Calm duration = number of consecutive non-stress windows up to
and including the current one, without a gap > 10 min, times 5 min. Target = a stress onset (first
window of >= 2 consecutive stress windows, as in the paper) within (t, t + 10 min] with no gap.
Windows at >= 15 min of calm with a 60-min history are the paper's forecast points; their target
is checked against the paper's target for consistency.
95% intervals: participant (cluster) bootstrap, 2,000 resamples, so repeated observations within
a participant are not treated as independent.
Run: python3 calm_recurrence.py -> outputs/calm_recurrence.json, outputs/figures_bold/fig_calm_recurrence.png
    """
    warnings.filterwarnings("ignore")

    w, d = pp.data()
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    rows = []
    for pid, q in w.groupby("Participant"):
        st, gp, t = q["state"].to_numpy(), q["gap_min"].to_numpy(), q["dt"].to_numpy()
        n = len(st)
        onset = np.zeros(n, bool)
        for i in range(n):
            if st[i] == 1 and (i == 0 or st[i-1] == 0 or gp[i] > 10) and i + 1 < n and st[i+1] == 1 and gp[i+1] <= 10:
                onset[i] = True
        run = 0
        for i in range(n):
            if st[i] != 0:
                run = 0; continue
            run = run + 1 if (i > 0 and st[i-1] == 0 and gp[i] <= 10) else 1
            tgt, j = 0, i + 1
            while j < n and gp[j] <= 10 and (t[j] - t[i]) <= np.timedelta64(10, "m"):
                if onset[j]: tgt = 1; break
                j += 1
            rows.append((pid, t[i], run * 5, tgt))
    r = pd.DataFrame(rows, columns=["Participant", "dt", "calm_min", "target"])

    # consistency with the paper's forecast points (>= 15 min calm, 60-min history)
    m = d[["Participant", "dt", "target"]].merge(r, on=["Participant", "dt"], suffixes=("_paper", "_here"))
    agree = float((m.target_paper == m.target_here).mean())

    edges = [(5, 5), (10, 10), (15, 15), (20, 20), (25, 25), (30, 30), (35, 45), (50, 60), (65, 90), (95, 120), (125, 10**6)]
    labels = ["5", "10", "15", "20", "25", "30", "35–45", "50–60", "65–90", "95–120", ">120"]
    r["bin"] = -1
    for k, (a, b) in enumerate(edges):
        r.loc[(r.calm_min >= a) & (r.calm_min <= b), "bin"] = k
    parts = r.Participant.unique()
    tab = r.groupby(["Participant", "bin"]).target.agg(["sum", "count"]).unstack(fill_value=0)
    S, C = tab["sum"].reindex(columns=range(len(edges)), fill_value=0), tab["count"].reindex(columns=range(len(edges)), fill_value=0)
    point = S.sum() / C.sum()
    rng = np.random.default_rng(2026)
    B = []
    for _ in range(2000):
        bp = rng.choice(parts, len(parts), replace=True)
        B.append(S.loc[bp].sum() / C.loc[bp].sum().replace(0, np.nan))
    B = pd.DataFrame(B)
    R = {"n_windows": int(len(r)), "agreement_with_paper_targets": round(agree, 4), "bins": []}
    for k, lab in enumerate(labels):
        R["bins"].append({"calm_min": lab, "n": int(C[k].sum()), "participants": int((C[k] > 0).sum()),
                          "p": round(float(point[k]), 4), "lo": round(float(B[k].quantile(0.025)), 4),
                          "hi": round(float(B[k].quantile(0.975)), 4)})
    fp = r[r.calm_min >= 15]
    R["p_15plus_all_calm_windows"] = round(float(fp.target.mean()), 4)
    (rc.OUT / "calm_recurrence.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))

    # ---- figure (paper style)
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.labelweight": "bold", "font.weight": "bold",
                         "axes.linewidth": 1.4, "xtick.labelsize": 12, "ytick.labelsize": 12})
    fig, ax = plt.subplots(figsize=(13.5, 4.1), dpi=200)
    x = np.arange(len(labels)); pv = np.array([b["p"] for b in R["bins"]]) * 100
    lo = np.array([b["lo"] for b in R["bins"]]) * 100; hi = np.array([b["hi"] for b in R["bins"]]) * 100
    ax.axvspan(-0.5, 1.5, color="#F3D9D2", alpha=0.6, lw=0)
    ax.text(0.5, max(hi) * 1.02, "shorter than the\n15-min calm required", ha="center", va="bottom", fontsize=11, color="#8A2F20")
    ax.errorbar(x, pv, yerr=[pv - lo, hi - pv], fmt="o-", color="#C0452F", ecolor="#C0452F", lw=2.4, ms=8, capsize=5, elinewidth=1.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\nn={b['n']:,}" for l, b in zip(labels, R["bins"])], fontsize=10.5)
    ax.set_xlabel("Duration of the current calm period (min)")
    ax.set_ylabel("New episode\nwithin 10 min (%)")
    ax.set_ylim(0, max(hi) * 1.18); ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (rc.OUT / "figures_bold").mkdir(parents=True, exist_ok=True)
    fig.savefig(rc.OUT / "figures_bold" / "fig_calm_recurrence.png", facecolor="white")
    print("saved figure")


def relapse_features():
    """Section V-D — pre-specified test of two model upgrades (final 47-participant data).

Reference (A): our model, logistic regression on 4 SNS features.
Candidates   : (B) GAM-style logistic (cubic splines, 5 knots, on the same 4 features)
               (C) logistic on 4 SNS features + relapse features
               (D) GAM-style logistic on 4 SNS features + relapse features
Relapse features (SNS-derived, past-only, computed at the decision point):
  minutes since the last stress episode ended (capped at 240; 240 if none),
  duration and peak SNS of that episode (0 if none), episodes so far that day,
  maximum SNS in the previous 60 minutes.
Decision rule (fixed before running): a candidate replaces (A) only if its pooled AUPRC gain
over (A) has a 95% participant-bootstrap interval above zero AND its participant-macro AUC is
not worse than (A)'s (interval of the difference not entirely below zero).
Run: python3 relapse_gam.py -> outputs/relapse_gam.json
    """
    warnings.filterwarnings("ignore")

    REL = ["min_since_ep", "last_ep_dur", "last_ep_peak", "eps_today", "max_sns_60"]
    w, d = pp.data()
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)

    # episodes: runs of >= 2 stress windows without a gap > 10 min (same rule as the onset definition)
    feat = {c: np.zeros(len(w)) for c in REL}
    for _, idx in w.groupby("Participant").groups.items():
        idx = np.asarray(idx)
        st = w.loc[idx, "state"].to_numpy(); gp = w.loc[idx, "gap_min"].to_numpy()
        t = w.loc[idx, "dt"].to_numpy(); s = w.loc[idx, "SNSindex"].to_numpy(float)
        day = pd.to_datetime(t).normalize().to_numpy()
        eps = []                                   # (start_i, end_i)
        i = 0
        while i < len(st):
            if st[i] != 1: i += 1; continue
            j = i + 1
            while j < len(st) and st[j] == 1 and gp[j] <= 10: j += 1
            if j - i >= 2: eps.append((i, j - 1))
            i = j
        ends = np.array([e for _, e in eps]); starts = np.array([b for b, _ in eps])
        for k in range(len(idx)):
            done = np.where(ends < k)[0]           # episodes fully finished before window k
            if len(done):
                b, e = eps[done[-1]]
                feat["min_since_ep"][idx[k]] = min((t[k] - t[e]) / np.timedelta64(1, "m"), 240.0)
                feat["last_ep_dur"][idx[k]] = (e - b + 1) * 5.0
                feat["last_ep_peak"][idx[k]] = np.nanmax(s[b:e + 1])
                feat["eps_today"][idx[k]] = int(np.sum(day[starts[done]] == day[k]))
            else:
                feat["min_since_ep"][idx[k]] = 240.0
            m = (t < t[k]) & (t >= t[k] - np.timedelta64(60, "m"))
            feat["max_sns_60"][idx[k]] = np.nanmax(s[m]) if m.any() else s[k]
    for c in REL:
        w[c] = feat[c]
    d = d.merge(w[["Participant", "dt"] + REL], on=["Participant", "dt"], how="left")
    for c in REL:
        d[c] = d[c].fillna(0.0)

    def gam():
        return Pipeline([("sp", SplineTransformer(n_knots=5, degree=3)), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=4000, class_weight="balanced", C=0.1, random_state=rc.SEED))])

    y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
    S = {"A_logistic": oof(d, pp.SNS), "B_gam": oof(d, pp.SNS, gam),
         "C_logistic_relapse": oof(d, pp.SNS + REL), "D_gam_relapse": oof(d, pp.SNS + REL, gam)}
    s_p = d["SNSindex"].to_numpy(float)
    rng = np.random.default_rng(2026)
    P = np.unique(g); idxp = {q: np.where(g == q)[0] for q in P}
    boots = [np.concatenate([idxp[q] for q in rng.choice(P, len(P))]) for _ in range(1000)]
    thr0 = np.zeros(len(y))
    rows = {k: pp.per_participant(y, v, thr0, g, prob=False) for k, v in S.items()}
    rows["persistence"] = pp.per_participant(y, s_p, thr0, g, prob=False)
    R = {}
    for k, v in S.items():
        r = {"pooled_auprc": round(ap(y, v), 3), "pooled_auroc": round(auc(y, v), 3),
             "macro_auprc": round(pp.macro(rows[k], "auprc"), 3), "macro_auc": round(pp.macro(rows[k], "auc"), 3)}
        for ref, sref in (("persistence", s_p), ("A_logistic", S["A_logistic"])):
            if k == ref: continue
            D = [ap(y[b], v[b]) - ap(y[b], sref[b]) for b in boots]
            r[f"pooled_auprc_vs_{ref}"] = [round(float(np.mean(D)), 3)] + [round(float(x), 3) for x in np.percentile(D, [2.5, 97.5])]
            r[f"macro_auc_vs_{ref}"] = pp.paired(rows[k], rows[ref], "auc", rng)
            r[f"macro_auprc_vs_{ref}"] = pp.paired(rows[k], rows[ref], "auprc", rng)
        R[k] = r
        print(k, json.dumps(r), flush=True)
    # pre-specified decision
    dec = {}
    for k in ("B_gam", "C_logistic_relapse", "D_gam_relapse"):
        lo = R[k]["pooled_auprc_vs_A_logistic"][1]; mac_hi = R[k]["macro_auc_vs_A_logistic"]["ci"][1]
        dec[k] = bool(lo > 0 and mac_hi >= 0)
    R["replaces_our_model"] = dec
    print("replaces our model:", dec)
    # logistic coefficients of (C) on all data, standardized, for interpretation
    m = logit().fit(d[pp.SNS + REL].to_numpy(float), y)
    R["C_coefficients"] = dict(zip(pp.SNS + REL, [round(float(c), 3) for c in m.named_steps["clf"].coef_.ravel()]))
    print("C coefficients:", R["C_coefficients"])
    (rc.OUT / "relapse_gam.json").write_text(json.dumps(R, indent=1))


def timing_models():
    """Shared helpers (data loading, 60-min sequences) and the timing models:
time-to-onset regression and Cox model.
Run: python3 timing_models.py   -> outputs/tto_cox.json
    """
    warnings.filterwarnings("ignore")

    FULL_CLEAN = ["SNSindex", "sns_delta_15min", "sns_z_past", "HR", "hr_delta_15min", "hr_z_past",
                  "Cadence", "Speed", "is_work", "is_driving", "hour_sin", "hour_cos", "streak"]
    # leaky original features (full-recording z-scores), kept only to reproduce the old numbers
    FULL_ORIG = [c.replace("sns_z_past", "sns_z_full").replace("hr_z_past", "hr_z_full") for c in FULL_CLEAN]
    SNS_CLEAN = ["SNSindex", "sns_delta_15min", "sns_z_past", "streak"]
    SEEDS = (42, 7, 2026)

    # ----------------------------------------------------------------- data

    # ----------------------------------------------------------------- evaluation helpers
    def fold_stats(y, g, oof):
        f = []
        for _, te in GroupKFold(5).split(oof, y, g):
            if 0 < y[te].sum() < len(te):
                f.append(ap(y[te], oof[te]))
        return {"auprc": round(ap(y, oof), 3), "auroc": round(roc_auc_score(y, oof), 3),
                "fold_mean": round(float(np.mean(f)), 3), "fold_sd": round(float(np.std(f)), 3)}

    def oof_tab(X, y, g, factory):
        o = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            o[te] = factory().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return o

    def enrich(w):
        parts = []
        for _, g in w.groupby("Participant", sort=False):
            g = g.copy()
            s = g["SNSindex"]
            for k in (1, 2, 3):
                g[f"sns_lag{k}"] = s.shift(k)
            g["sns_roll_mean_15"] = s.rolling(3, min_periods=3).mean()
            g["sns_roll_max_15"] = s.rolling(3, min_periods=3).max()
            g["sns_accel"] = g["sns_delta_15min"] - g["sns_delta_15min"].shift(1)
            gap = g["gap_min"].to_numpy()
            bad = np.zeros(len(g), bool)
            for i in np.where(gap > 10)[0]:
                if i > 0:
                    bad[max(0, i - 3):i + 1] = True
            g.loc[bad, ["sns_lag1", "sns_lag2", "sns_lag3", "sns_roll_mean_15", "sns_roll_max_15", "sns_accel"]] = np.nan
            parts.append(g)
        return pd.concat(parts, ignore_index=True)

    EXTRA = ["sns_lag1", "sns_lag2", "sns_lag3", "sns_roll_mean_15", "sns_roll_max_15", "sns_accel"]

    def tto(w, feats):
        m = (w["state"] == 0) & (w["streak"] >= 3) & w["minutes_to_next_onset"].notna() & (w["history_ok"] == 1)
        d = w.loc[m].replace([np.inf, -np.inf], np.nan).dropna(subset=feats + EXTRA)
        X, y, g = d[feats + EXTRA].to_numpy(float), d["minutes_to_next_onset"].to_numpy(float), d["Participant"].to_numpy()
        pred, base = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            pred[te] = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200,
                                                     min_samples_leaf=30, random_state=42).fit(X[tr], y[tr]).predict(X[te])
            base[te] = np.median(y[tr])                 # training-fold median (original used all data)
        return {"n": int(len(y)), "mae": round(mean_absolute_error(y, pred), 1),
                "mae_median_baseline": round(mean_absolute_error(y, base), 1)}

    def cox(w, feats):
        m = (w["state"] == 0) & (w["streak"] >= 3) & (w["history_ok"] == 1)
        d = w.loc[m].replace([np.inf, -np.inf], np.nan).dropna(subset=feats).copy()
        t = d["minutes_to_next_onset"]
        d["event"] = t.notna().astype(int)
        d["duration"] = t.fillna(120.0).clip(5.0, 120.0)
        g = d["Participant"].to_numpy()
        risk = np.full(len(d), np.nan)
        for tr, te in GroupKFold(5).split(d, groups=g):
            train = d.iloc[tr][feats + ["duration", "event"]]
            keep = [c for c in feats if train[c].std() > 1e-8]
            cph = CoxPHFitter(penalizer=0.1).fit(train[keep + ["duration", "event"]], "duration", "event")
            risk[te] = cph.predict_partial_hazard(d.iloc[te][keep]).to_numpy().ravel()
        return {"n": int(len(d)), "event_rate": round(float(d["event"].mean()), 3),
                "c_cox": round(concordance_index(d["duration"], -risk, d["event"]), 3),
                "c_persist": round(concordance_index(d["duration"], -d["SNSindex"], d["event"]), 3)}

    # ----------------------------------------------------------------- main
    def main():
        """Time-to-onset regression and Cox model reported in the paper (Sections 5.4 and 5.6)."""
        w = load(); we = enrich(w)
        cox_cols = ["SNSindex", "sns_delta_15min", "sns_z_past", "streak", "HR", "hr_z_past",
                    "is_work", "is_driving", "hour_sin", "hour_cos"]
        R = {"tto": tto(we, FULL_CLEAN), "cox": cox(we, cox_cols)}
        (rc.OUT / "tto_cox.json").write_text(json.dumps(R, indent=1, default=float))
        print(json.dumps(R, indent=1, default=float))

    main()



STEPS = ['recurrence_by_calm', 'relapse_features', 'timing_models']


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
