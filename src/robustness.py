"""Section VI: robustness analyses. Persistence and AR(1) comparisons and the hysteresis rule,
stress thresholds, non-overlapping points, transfer, fold assignments, within-participant training,
and one additional check not reported in the paper.
Run: python3 robustness.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import json
import sys
import warnings
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score, roc_auc_score as auc
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers


def baselines_and_hysteresis():
    """Robustness checks (Sections V-A, VI-A): threshold-aware baselines, leakage audit, hysteresis rule.

Check 1  Threshold-aware baselines. Is the logistic lift more than "SNS is close to 1.0"?
   1a  pooled AR(1) crossing probability (fit on training participants only)
   1b  person-adaptive AR(1): each person's own PAST data only, shrunk to pooled
Check 1c Leakage audit: the ORIGINAL sns_z_person used each person's FULL-series mean/SD
   (includes the future and the test fold). data.py now makes sns_z_person / hr_z_person past-only;
   the old version is kept as sns_z_full / hr_z_full so this audit stays reproducible.
Check 2  Hysteresis episode rule: enter Stress at SNS > 1.0, leave only when SNS < exit.

Everything uses the same conditioning as pi_aligned.py: 12-window finite block,
currently No-Stress, calm streak >= 3, target = onset within 10 min,
GroupKFold(5) by participant, class-balanced logistic C=0.1.

Standalone: needs only outputs/windows.csv (no torch).
Run:  python3 robustness_checks.py
    """
    # ----------------------------------------------------------------- labels

    # ----------------------------------------------------------------- AR(1) baselines

    # ----------------------------------------------------------------- learned models

    # ----------------------------------------------------------------- main
    def run(w0: pd.DataFrame, exit_thr, label: str, rng) -> tuple[list, list]:
        w = rebuild(w0, exit_thr)
        d = decision_points(w)
        y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
        SNS_ORIG = ["SNSindex", "sns_delta_15min", "sns_z_full", "streak"]      # leaky, audit only
        SNS_PAST = ["SNSindex", "sns_delta_15min", "sns_z_past", "streak"]
        SNS_NOZ = ["SNSindex", "sns_delta_15min", "streak"]
        s = {"persist": d["SNSindex"].to_numpy()}
        s["ar1_pooled"], s["ar1_person_adaptive"] = ar_scores(w, d, exit_thr)
        s["logit_sns_origz"] = logistic_oof(d, SNS_ORIG)
        s["logit_sns_pastz"] = logistic_oof(d, SNS_PAST)
        s["logit_sns_noz"] = logistic_oof(d, SNS_NOZ)
        s["logit_full_origz"] = logistic_oof(d, SNS_ORIG + COVARS_FULLZ)
        s["logit_full_pastz"] = logistic_oof(d, SNS_PAST + COVARS_PAST)
        rows = [{"scenario": label, "model": k, "n": len(y), "pos": y.mean(), "auprc": ap(y, v),
                 "auroc": roc_auc_score(y, v)} for k, v in s.items()]
        comps = [("logit_sns_origz", "persist"), ("logit_sns_pastz", "persist"),
                 ("logit_sns_noz", "persist"), ("ar1_person_adaptive", "persist"),
                 ("logit_sns_pastz", "ar1_person_adaptive"), ("logit_full_pastz", "logit_sns_pastz")]
        crows = []
        for a, b in comps:
            m, lo, hi, p = boot_diff(y, g, s[a], s[b], rng)
            crows.append({"scenario": label, "comparison": f"{a} - {b}", "diff": m, "ci_lo": lo, "ci_hi": hi, "p_le_0": p})
        print(f"\n== {label}: n={len(y):,} pos={y.mean():.3f}")
        for r in rows:
            print(f"  {r['model']:24s} AUPRC={r['auprc']:.3f}  AUROC={r['auroc']:.3f}")
        for c in crows:
            print(f"  {c['comparison']:44s} {c['diff']:+.3f} [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}]  P(<=0)={c['p_le_0']:.3f}")
        return rows, crows

    def main():
        w0 = pd.read_csv(OUT / "windows.csv", low_memory=False)
        w0["dt"] = pd.to_datetime(w0["dt"])
        w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
        rng = np.random.default_rng(SEED)
        R, C = [], []
        for exit_thr, label in [(None, "standard (>1.0)"), (0.9, "hysteresis exit<0.9"), (0.8, "hysteresis exit<0.8")]:
            r, c = run(w0, exit_thr, label, rng)
            R += r; C += c
        pd.DataFrame(R).to_csv(OUT / "robustness_models.csv", index=False)
        pd.DataFrame(C).to_csv(OUT / "robustness_comparisons.csv", index=False)
        print("\nSaved outputs/robustness_models.csv and outputs/robustness_comparisons.csv")
    main()


def reviewer_checks(argv=None):
    """Robustness analyses (Section VI): thresholds, overlap, feature redundancy, transfer.
All use leak-free features (past-only z) and participant-level CV.

  threshold   Does the result depend on the fixed 1.0 threshold?     (thresholds 0.75 / 1.0 / 1.25)
  overlap     Do overlapping windows inflate the evidence?            (non-overlapping subsets)
  hr          Is HR redundant with SNS by construction?               (feature-group ablation + correlation)
  transfer    Does it generalize beyond the training population?     (train HP -> test SP and reverse)
  trajectory  Corrected pre-onset figure                              (onset vs matched non-onset calm windows)

Run:  python3 reviewer_checks.py <task>     (each task writes outputs/reviewer_<task>.json)
    """
    argv = list(argv) if argv is not None else ['', 'threshold']
    SNS = ["SNSindex", "sns_delta_15min", "sns_z_past", "streak"]
    HR3 = ["HR", "hr_delta_15min", "hr_z_past"]
    ACT = ["Cadence", "Speed", "is_work", "is_driving", "hour_sin", "hour_cos"]
    rng = np.random.default_rng(rc.SEED)

    def base_data(thr=1.0):
        rc.THR = thr
        w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
        w0["dt"] = pd.to_datetime(w0["dt"])
        w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
        w = rc.rebuild(w0, None)
        d = rc.decision_points(w)
        return w, d

    def ci(y, g, a, b):
        m, lo, hi, p = rc.boot_diff(y, g, a, b, rng)
        return {"diff": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "p": round(p, 3)}

    def task_threshold():
        R = []
        for thr in (0.75, 1.0, 1.25):
            _, d = base_data(thr)
            y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
            p, s = oof(d, SNS), d["SNSindex"].to_numpy()
            R.append({"thr": thr, "n": int(len(y)), "pos": round(float(y.mean()), 3),
                      "persist": round(ap(y, s), 3), "logit": round(ap(y, p), 3), "lift": ci(y, g, p, s)})
            print(R[-1], flush=True)
        rc.THR = 1.0
        return R

    def task_overlap():
        _, d = base_data()
        d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
        p, s = oof(d, SNS), d["SNSindex"].to_numpy()
        # (a) greedy thinning: no two kept points within 15 min, so target windows never overlap
        keep = np.zeros(len(d), bool)
        for _, idx in d.groupby("Participant").groups.items():
            last = None
            for i in idx:
                t = d.at[i, "dt"]
                if last is None or (t - last).total_seconds() >= 15 * 60:
                    keep[i] = True; last = t
        # (b) one point per calm stretch: the first eligible window (streak exactly 3)
        first = (d["streak"] == 3).to_numpy()
        R = {}
        for name, m in (("all_points", np.ones(len(d), bool)), ("non_overlapping", keep), ("first_per_calm_stretch", first)):
            y, g = d["target"].to_numpy()[m], d["Participant"].to_numpy()[m]
            R[name] = {"n": int(m.sum()), "onsets": int(y.sum()), "pos": round(float(y.mean()), 3),
                       "persist": round(ap(y, s[m]), 3), "logit": round(ap(y, p[m]), 3), "lift": ci(y, g, p[m], s[m])}
            print(name, R[name], flush=True)
        return R

    def task_hr():
        w, d = base_data()
        y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
        sets = {"SNS": SNS, "SNS + HR": SNS + HR3, "SNS + activity/time": SNS + ACT, "SNS + all": SNS + HR3 + ACT,
                "HR only": HR3 + ["streak"], "activity/time only": ACT + ["streak"], "HR + activity/time": HR3 + ACT + ["streak"]}
        P = {k: oof(d, v) for k, v in sets.items()}
        R = {"auprc": {k: round(ap(y, v), 3) for k, v in P.items()}, "persist": round(ap(y, d["SNSindex"]), 3),
             "ci": {"SNS+HR vs SNS": ci(y, g, P["SNS + HR"], P["SNS"]),
                    "SNS+activity/time vs SNS": ci(y, g, P["SNS + activity/time"], P["SNS"])}}
        r = [np.corrcoef(q["SNSindex"], q["HR"])[0, 1] for _, q in w.dropna(subset=["SNSindex", "HR"]).groupby("Participant") if len(q) > 20]
        R["within_person_r_SNS_HR"] = {"median": round(float(np.median(r)), 2), "q1": round(float(np.quantile(r, .25)), 2),
                                       "q3": round(float(np.quantile(r, .75)), 2)}
        print(json.dumps(R, indent=1), flush=True)
        return R

    def task_transfer():
        _, d = base_data()
        R = {}
        for tr_grp, te_grp in (("HP", "SP"), ("SP", "HP")):
            tr, te = d[d["Profession"] == tr_grp], d[d["Profession"] == te_grp]
            m = logit().fit(tr[SNS].to_numpy(float), tr["target"].to_numpy())
            p = m.predict_proba(te[SNS].to_numpy(float))[:, 1]
            y, g, s = te["target"].to_numpy(), te["Participant"].to_numpy(), te["SNSindex"].to_numpy()
            R[f"train {tr_grp} -> test {te_grp}"] = {
                "train_people": int(tr["Participant"].nunique()), "test_people": int(te["Participant"].nunique()),
                "n_test": int(len(y)), "pos": round(float(y.mean()), 3), "persist": round(ap(y, s), 3),
                "logit": round(ap(y, p), 3), "lift": ci(y, g, p, s)}
            print(R[f"train {tr_grp} -> test {te_grp}"], flush=True)
        return R

    def task_trajectory():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        w = ra.load()
        X, y, g = ra.sequences(w, ["SNSindex"])
        S = X[:, :, 0]
        t = np.arange(-55, 1, 5)
        fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=200)
        out = {}
        for lab, m, col in (("Onset within 10 min", y == 1, "#D2553F"), ("No onset within 10 min", y == 0, "#3E7C78")):
            # participant-level bootstrap CI of the mean trajectory
            mu = S[m].mean(0)
            people = np.unique(g[m]); idx = {p: np.where(m & (g == p))[0] for p in people}
            B = np.array([S[np.concatenate([idx[p] for p in rng.choice(people, len(people))])].mean(0) for _ in range(500)])
            lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
            ax.plot(t, mu, "-o", color=col, lw=2.2, ms=4, label=f"{lab} (n = {int(m.sum()):,})")
            ax.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
            out[lab] = [round(float(v), 3) for v in mu]
        ax.axhline(1.0, color="#1E2A3A", ls=":", lw=1.2); ax.text(-24, 1.03, "Stress threshold (1.0)", fontsize=9, color="#1E2A3A")
        ax.axvspan(-10, 0, color="#E6EFEE", zorder=0); ax.text(-5, 1.12, "calm required\n(last 15 min)", fontsize=8, color="#5E6B73", ha="center", va="top")
        ax.axvline(-10, color="#B7C0C5", lw=0.8)
        ax.set_xlabel("Minutes before the decision point (both groups calm for ≥ 15 min)")
        ax.set_ylabel("Mean SNSindex (95% CI)"); ax.set_ylim(-0.32, 1.22)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.47))
        fig.tight_layout()
        (rc.OUT / "figures").mkdir(exist_ok=True)
        fig.savefig(rc.OUT / "figures" / "44_preonset_matched.png", facecolor="white")
        print(out)
        return out

    task = argv[1]
    fn = {"threshold": task_threshold, "overlap": task_overlap, "hr": task_hr, "transfer": task_transfer,
          "trajectory": task_trajectory}[task]
    (rc.OUT / f"reviewer_{task}.json").write_text(json.dumps(fn(), indent=1))


def stress_thresholds():
    """Stress thresholds 0.75 and 1.25 (Section VI-A)."""
    reviewer_checks(["", "threshold"])


def non_overlapping_points():
    """Forecast points at least 15 minutes apart (Section VI-C)."""
    reviewer_checks(["", "overlap"])


def transfer_between_professions():
    """Train on one profession, test on the other (Section VI-C)."""
    reviewer_checks(["", "transfer"])


def fold_assignments():
    """Fold-assignment robustness check (Section VI-B).

The primary participant-separated 5-fold assignment (GroupKFold) is kept as the main analysis.
Five additional prespecified random participant assignments (seeds 1-5), balanced in
participant counts across the 5 outer folds, are evaluated the same way. Within each
assignment: models refit, thresholds chosen on training participants only, participant-macro
metrics and paired persistence contrasts computed. Summaries (mean, SD, range across all six
assignments) describe sensitivity to fold assignment; they are NOT confidence intervals or
independent replications (same cohort reused).

Models are unchanged from the deck: our model (class-balanced L2 logistic, SNS features),
logistic with SNS + other inputs, random forest (SNS), persistence, base rate.

Run:  python3 fold_robustness.py   -> outputs/fold_robustness.json
    """
    warnings.filterwarnings("ignore")

    SEEDS = [1, 2, 3, 4, 5]
    rf = lambda: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                        class_weight="balanced_subsample", random_state=42, n_jobs=-1)

    def assignments(g):
        people = np.unique(g)
        out = {"primary (GroupKFold)": list(GroupKFold(5).split(g, g, g))}
        for s in SEEDS:
            perm = np.random.default_rng(s).permutation(people)
            fold_of = {p: i % 5 for i, p in enumerate(perm)}          # balanced participant counts
            f = np.array([fold_of[p] for p in g])
            out[f"random seed {s}"] = [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(5)]
        return out

    def oof(X, y, folds, factory):
        o = np.zeros(len(y))
        for tr, te in folds:
            o[te] = factory().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return o

    def main():
        w, d = pp.data()
        y, g = d["target"].to_numpy(), d["Participant"].to_numpy()
        XS, XF = d[pp.SNS].to_numpy(float), d[pp.FULL].to_numpy(float)
        per_assign = {}
        for name, folds in assignments(g).items():
            scores = {"Our model (logistic, SNS)": (oof(XS, y, folds, logit), True),
                      "Logistic, SNS + other inputs": (oof(XF, y, folds, logit), True),
                      "Random forest, SNS": (oof(XS, y, folds, rf), True),
                      "Persistence": (d["SNSindex"].to_numpy(float), False)}
            base = np.zeros(len(y))
            for tr, te in folds:
                base[te] = y[tr].mean()
            rows = {}
            for k, (s, prob) in scores.items():
                thr = np.zeros(len(y))
                for tr, te in folds:
                    thr[te] = pp.choose_threshold(s[tr], y[tr], g[tr])
                rows[k] = pp.per_participant(y, s, thr, g, prob=prob)
            rows["Base rate"] = pp.per_participant(y, base, np.full(len(y), 0.5), g)
            res = {k: {m: pp.macro(rows[k], m) for m in ("auc", "auprc", "ba", "sens", "spec", "brier")} for k in rows}
            for k in rows:
                if k in ("Persistence", "Base rate"):
                    continue
                for m in ("auc", "auprc", "ba"):
                    common = [p for p in rows[k] if m in rows[k][p] and m in rows["Persistence"][p]]
                    res[k][f"{m}_minus_persistence"] = float(np.mean([rows[k][p][m] - rows["Persistence"][p][m] for p in common]))
            per_assign[name] = res
            print(name, {k: (round(v["auc"], 3), round(v["auprc"], 3)) for k, v in res.items()}, flush=True)

        summary = {}
        models = list(next(iter(per_assign.values())).keys())
        for k in models:
            summary[k] = {}
            for m in next(iter(per_assign.values()))[k]:
                v = np.array([per_assign[a][k][m] for a in per_assign], float)
                if np.all(np.isnan(v)):
                    continue
                summary[k][m] = {"mean": round(float(np.nanmean(v)), 3), "sd": round(float(np.nanstd(v, ddof=1)), 3),
                                 "min": round(float(np.nanmin(v)), 3), "max": round(float(np.nanmax(v)), 3)}
        (rc.OUT / "fold_robustness.json").write_text(json.dumps({"per_assignment": per_assign, "summary": summary}, indent=1))
        print()
        for k in models:
            s = summary[k]
            line = f"{k:32s} AUC {s['auc']['mean']:.3f}±{s['auc']['sd']:.3f} [{s['auc']['min']:.3f},{s['auc']['max']:.3f}]  AUPRC {s['auprc']['mean']:.3f}±{s['auprc']['sd']:.3f} [{s['auprc']['min']:.3f},{s['auprc']['max']:.3f}]"
            if "auc_minus_persistence" in s:
                a, b = s["auc_minus_persistence"], s["auprc_minus_persistence"]
                line += f"  | vs persistence: AUC {a['mean']:+.3f} [{a['min']:+.3f},{a['max']:+.3f}]  AUPRC {b['mean']:+.3f} [{b['min']:+.3f},{b['max']:+.3f}]"
            print(line)

    main()


def within_participant_training():
    """Section VI-B — can our model beat persistence PER PERSON if it is trained for within-person ranking?

Same model family (logistic regression) and same SNS features as our model; only the
training objective changes. All variants: 5-fold participant-grouped CV, participant-macro
metrics, paired bootstrap vs persistence (2,000 participant resamples).

  pooled           our model as in the deck (class-balanced L2 logistic, pooled training)
  pooled_tunedC    same, but C chosen by inner participant-grouped CV on per-person AUC
  pairwise         within-person ranking: logistic regression on (positive − negative)
                   feature differences formed only WITHIN each training participant
                   (directly optimizes within-person AUC; conditional-logit style)
  pairwise_tunedC  pairwise, with C tuned on inner per-person AUC
Also re-scores pooled vs persistence under the hysteresis episode rule (exit < 0.8).

Run:  python3 within_person.py   -> outputs/within_person.json
    """
    warnings.filterwarnings("ignore")
    SNS = pp.SNS
    CS = [0.001, 0.01, 0.1, 1.0, 10.0]
    rng = np.random.default_rng(2026)

    def macro_auc(y, s, g):
        v = [roc_auc_score(y[g == p], s[g == p]) for p in np.unique(g) if 0 < y[g == p].sum() < (g == p).sum()]
        return float(np.mean(v)) if v else np.nan

    class Pairwise:
        """Logistic regression on within-person (pos − neg) differences; score = w·x."""
        def __init__(self, C=0.1, max_pairs=4000, seed=0):
            self.C, self.max_pairs, self.seed = C, max_pairs, seed

        def fit(self, X, y, g):
            self.sc = StandardScaler().fit(X)
            Z = self.sc.transform(X)
            r = np.random.default_rng(self.seed)
            D = []
            for p in np.unique(g):
                m = g == p
                pos, neg = Z[m & (y == 1)], Z[m & (y == 0)]
                if len(pos) == 0 or len(neg) == 0:
                    continue
                ii = r.integers(0, len(pos), min(self.max_pairs, len(pos) * len(neg)))
                jj = r.integers(0, len(neg), len(ii))
                D.append(pos[ii] - neg[jj])
            D = np.vstack(D)
            Xp = np.vstack([D, -D]); yp = np.r_[np.ones(len(D)), np.zeros(len(D))]
            self.clf = LogisticRegression(C=self.C, fit_intercept=False, max_iter=3000).fit(Xp, yp)
            return self

        def score(self, X):
            return self.sc.transform(X) @ self.clf.coef_.ravel()

    def tune_C(X, y, g, kind):
        best, bc = -1, None
        for C in CS:
            aucs = []
            for tr, va in GroupKFold(5).split(X, y, g):
                if kind == "pooled":
                    m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
                    sc = StandardScaler().fit(X[tr]); m.fit(sc.transform(X[tr]), y[tr])
                    s = m.decision_function(sc.transform(X[va]))
                else:
                    s = Pairwise(C).fit(X[tr], y[tr], g[tr]).score(X[va])
                aucs.append(macro_auc(y[va], s, g[va]))
            if np.nanmean(aucs) > best:
                best, bc = np.nanmean(aucs), C
        return bc

    def run(d, label):
        X, y, g = d[SNS].to_numpy(float), d["target"].to_numpy(), d["Participant"].to_numpy()
        folds = list(GroupKFold(5).split(X, y, g))
        S = {k: np.zeros(len(y)) for k in ("pooled", "pooled_tunedC", "pairwise", "pairwise_tunedC")}
        chosen = {"pooled_tunedC": [], "pairwise_tunedC": []}
        for tr, te in folds:
            S["pooled"][te] = logit().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            c1 = tune_C(X[tr], y[tr], g[tr], "pooled"); chosen["pooled_tunedC"].append(c1)
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=c1, class_weight="balanced", max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            S["pooled_tunedC"][te] = m.decision_function(sc.transform(X[te]))
            S["pairwise"][te] = Pairwise(0.1).fit(X[tr], y[tr], g[tr]).score(X[te])
            c2 = tune_C(X[tr], y[tr], g[tr], "pairwise"); chosen["pairwise_tunedC"].append(c2)
            S["pairwise_tunedC"][te] = Pairwise(c2).fit(X[tr], y[tr], g[tr]).score(X[te])
        thr0 = np.zeros(len(y))
        per = pp.per_participant(y, d["SNSindex"].to_numpy(float), thr0, g, prob=False)
        R = {"label": label, "n": int(len(y)), "persistence": {m: round(pp.macro(per, m), 3) for m in ("auc", "auprc")},
             "chosen_C": chosen, "models": {}}
        for k, s in S.items():
            rows = pp.per_participant(y, s, thr0, g, prob=False)
            R["models"][k] = {m: round(pp.macro(rows, m), 3) for m in ("auc", "auprc")}
            R["models"][k]["vs_persistence"] = {m: pp.paired(rows, per, m, rng) for m in ("auc", "auprc")}
            v = R["models"][k]
            print(f"{label:22s} {k:16s} AUC {v['auc']:.3f} AUPRC {v['auprc']:.3f} | vs persistence AUC {v['vs_persistence']['auc']} AUPRC {v['vs_persistence']['auprc']}", flush=True)
        print(f"{label:22s} persistence      AUC {R['persistence']['auc']:.3f} AUPRC {R['persistence']['auprc']:.3f}", flush=True)
        return R

    def main():
        w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
        w0["dt"] = pd.to_datetime(w0["dt"])
        w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
        out = {}
        for exit_thr, label in ((None, "standard (>1.0)"), (0.8, "hysteresis (exit<0.8)")):
            d = rc.decision_points(rc.rebuild(w0, exit_thr))
            out[label] = run(d, label)
        (rc.OUT / "within_person.json").write_text(json.dumps(out, indent=1))

    main()


def nested_elasticnet_check():
    """Additional check (not reported in the paper): the SNS features under a fully tuned protocol (final 47-participant data):
elastic-net logistic regression, alpha in {0, .25, .5, .75, 1} x 100 log-spaced lambda in [1e2, 1e-5],
chosen by participant-grouped 5-fold INNER CV using participant-macro AUC (mean AUC over inner-validation
participants with both classes, each participant weighted equally); refit on the outer-training set;
threshold from inner-CV predictions maximizing participant-macro balanced accuracy.
Reports pooled and participant-macro metrics, paired differences vs persistence, and vs our fixed-C model.
Run: python3 nested_elasticnet_check.py -> outputs/nested_elasticnet_check.json
    """
    warnings.filterwarnings("ignore")

    ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]; LAMBDAS = np.logspace(2, -5, 100)
    def make(a, lam, n):
        C = 1.0 / (lam * n)
        clf = (LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=3000) if a == 0 else
               LogisticRegression(penalty="elasticnet", l1_ratio=a, C=C, solver="saga", max_iter=3000, tol=1e-3))
        return Pipeline([("sc", StandardScaler()), ("clf", clf)])
    def macro_auc(y, s, g):
        v = [roc_auc_score_safe(y[g == p], s[g == p]) for p in np.unique(g)]
        v = [x for x in v if x is not None]; return float(np.mean(v)) if v else np.nan
    def roc_auc_score_safe(y, s):
        return auc(y, s) if 0 < y.sum() < len(y) else None
    def inner_select(X, y, g):
        folds = list(GroupKFold(5).split(X, y, g)); best, best_v = None, -1
        for a in ALPHAS:
            P = np.zeros((len(LAMBDAS), len(y)))
            for tr, va in folds:
                m = make(a, LAMBDAS[0], len(tr)); m.named_steps["clf"].set_params(warm_start=True)
                for k, lam in enumerate(LAMBDAS):
                    m.named_steps["clf"].set_params(C=1.0 / (lam * len(tr))); m.fit(X[tr], y[tr])
                    P[k, va] = m.decision_function(X[va])
            vals = [macro_auc(y, P[k], g) for k in range(len(LAMBDAS))]
            k = int(np.nanargmax(vals))
            if vals[k] > best_v: best_v, best = vals[k], (a, LAMBDAS[k])
        a, lam = best; inner = np.zeros(len(y))
        for tr, va in folds: inner[va] = make(a, lam, len(tr)).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        return a, lam, inner, best_v

    w, d = pp.data(); X = d[pp.SNS].to_numpy(float); y = d["target"].to_numpy(); g = d["Participant"].to_numpy()
    pred, thr, info = np.zeros(len(y)), np.zeros(len(y)), []
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
        a, lam, inner, v = inner_select(X[tr], y[tr], g[tr])
        t = pp.choose_threshold(inner, y[tr], g[tr])
        pred[te] = make(a, lam, len(tr)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]; thr[te] = t
        info.append({"fold": k, "alpha": a, "lambda": float(lam), "inner_macro_auc": round(v, 4)}); print(info[-1], flush=True)
    rng = np.random.default_rng(2026); s = d["SNSindex"].to_numpy(float)
    rows = pp.per_participant(y, pred, thr, g)
    tp = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g): tp[te] = pp.choose_threshold(s[tr], y[tr], g[tr])
    per = pp.per_participant(y, s, tp, g, prob=False)
    ours = oof(d, pp.SNS); rows_ours = pp.per_participant(y, ours, np.zeros(len(y)), g, prob=False)
    P = np.unique(g); idx = {q: np.where(g == q)[0] for q in P}
    D = [ap(y[b], pred[b]) - ap(y[b], s[b]) for b in (np.concatenate([idx[q] for q in rng.choice(P, len(P))]) for _ in range(1000))]
    R = {"folds": info, "pooled_auprc": round(ap(y, pred), 3), "pooled_auroc": round(auc(y, pred), 3),
         "pooled_auprc_vs_persistence": [round(float(np.mean(D)), 3)] + [round(float(x), 3) for x in np.percentile(D, [2.5, 97.5])],
         "macro": pp.summarize(rows, rng),
         "macro_vs_persistence": {m: pp.paired(rows, per, m, rng) for m in ("auc", "auprc")},
         "macro_vs_our_fixedC": {m: pp.paired(pp.per_participant(y, pred, np.zeros(len(y)), g, prob=False), rows_ours, m, rng) for m in ("auc", "auprc")},
         "our_fixedC": {"pooled_auprc": round(ap(y, ours), 3), "pooled_auroc": round(auc(y, ours), 3)}}
    (rc.OUT / "nested_elasticnet_check.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if k not in ("folds", "macro")}))
    print("macro", {m: (v["mean"], v["ci"]) for m, v in R["macro"].items()})



STEPS = ['baselines_and_hysteresis', 'stress_thresholds', 'non_overlapping_points', 'transfer_between_professions', 'fold_assignments', 'within_participant_training', 'nested_elasticnet_check']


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
