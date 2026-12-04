"""Table V and Section V-E: alerts in practice. Model vs persistence at matched recall, the same
comparison with thresholds set on training participants, alternative alert rules, and calibration.
Run: python3 alerts.py
"""
from __future__ import annotations

import json
import warnings
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers
from types import SimpleNamespace


def matched_recall_setup():
    """Data, eligible onsets and metric functions shared by the two Table V analyses.
    """
    warnings.filterwarnings("ignore")

    LEVELS = (0.2, 0.3, 0.4, 0.5)
    HORIZON = np.timedelta64(10, "m")

    w, d = pp.data()
    d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
    y = d["target"].to_numpy()
    scores = {"model": oof(d, pp.SNS), "persistence": d["SNSindex"].to_numpy(float)}
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    pdays_by_p = w[w.Participant.isin(d.Participant.unique())].groupby("Participant").Day.nunique()

    # eligible onsets: first window of >=2 stress windows whose preceding window is a forecast point
    fp_index = {(p, t): k for k, (p, t) in enumerate(zip(d.Participant, d.dt))}
    onsets = []          # (participant, onset time, [forecast-point rows whose horizon contains the onset])
    for pid, q in w.groupby("Participant"):
        st, gp, t = q["state"].to_numpy(), q["gap_min"].to_numpy(), q["dt"].to_numpy()
        for i in range(1, len(st)):
            if not (st[i] == 1 and st[i-1] == 0 and gp[i] <= 10 and i + 1 < len(st)
                    and st[i+1] == 1 and gp[i+1] <= 10):
                continue
            if (pid, t[i-1]) not in fp_index:
                continue
            rows, j = [], i - 1
            while j >= 0 and st[j] == 0 and (t[i] - t[j]) <= HORIZON:
                if (pid, t[j]) in fp_index:
                    rows.append(fp_index[(pid, t[j])])
                if j == 0 or gp[j] > 10: break
                j -= 1
            onsets.append((pid, t[i], rows))
    on_pid = np.array([o[0] for o in onsets])

    def per_participant(alert):
        """Per-participant totals for a boolean alert vector (computed once, reused by the bootstrap)."""
        P = {}
        dts = d.dt.to_numpy()
        for p in np.unique(d.Participant):
            m = (d.Participant.to_numpy() == p)
            P[p] = {"alerts": int(alert[m].sum()), "hits": int((alert & (y == 1))[m].sum()),
                    "pdays": int(pdays_by_p.get(p, 0)), "ep": 0, "ep_warned": 0, "leads": []}
        for p, t_on, rows in onsets:
            P[p]["ep"] += 1
            fired = [r for r in rows if alert[r]]
            if fired:
                P[p]["ep_warned"] += 1
                P[p]["leads"].append((t_on - min(dts[r] for r in fired)) / np.timedelta64(1, "m"))
        return P

    def metrics(P, sel_p):
        tot = {k: sum(P[p][k] for p in sel_p) for k in ("alerts", "hits", "pdays", "ep", "ep_warned")}
        leads = np.array([l for p in sel_p for l in P[p]["leads"]])
        return {"precision": tot["hits"] / max(tot["alerts"], 1), "alerts_per_day": tot["alerts"] / max(tot["pdays"], 1),
                "episodes_anticipated": tot["ep_warned"] / max(tot["ep"], 1),
                "lead_median": float(np.median(leads)) if len(leads) else float("nan"),
                "lead_10min_share": float(np.mean(leads >= 10)) if len(leads) else float("nan")}

    return SimpleNamespace(d=d, y=y, scores=scores, w=w, pdays_by_p=pdays_by_p, onsets=onsets, on_pid=on_pid, per_participant=per_participant, metrics=metrics, LEVELS=LEVELS, HORIZON=HORIZON)


def table_v():
    """Practical comparison of the SNS-Trajectory model and the persistence baseline at matched
forecast-point recall (Table 5).

For each method and each recall level r (20, 30, 40, 50%), the alert threshold is the score that
flags a share r of the forecast points followed by a stress onset (pooled out-of-fold scores).
Reported per method and level:
  precision          share of alerts followed by a stress onset within 10 min
  alerts per day     alerts / participant-days (days of participants with forecast points)
  episodes anticipated
                     share of eligible stress onsets (onsets whose preceding window is a forecast
                     point, i.e. onsets after >= 15 min of calm) with at least one alert at a forecast
                     point whose 10-min horizon contains the onset; the same calm stretch, no gap
  lead time          onset time minus the time of the earliest such alert (5 or 10 min, because
                     only alerts whose 10-min horizon contains the onset count)
Differences (model minus persistence) get 95% participant-bootstrap intervals (2,000 resamples,
thresholds held fixed).
Run: python3 practical_comparison.py   -> outputs/practical_comparison.json
    """
    S = matched_recall_setup()
    d = S.d
    y = S.y
    scores = S.scores
    w = S.w
    pdays_by_p = S.pdays_by_p
    onsets = S.onsets
    on_pid = S.on_pid
    per_participant = S.per_participant
    metrics = S.metrics
    LEVELS = S.LEVELS
    HORIZON = S.HORIZON
    rng = np.random.default_rng(2026)
    parts = np.unique(d.Participant)
    R = {"eligible_onsets": len(onsets), "participant_days": int(pdays_by_p.sum()), "levels": []}
    for r in LEVELS:
        row = {"recall": r}
        alerts, PP = {}, {}
        for name, s in scores.items():
            thr = np.quantile(s[y == 1], 1 - r)
            alerts[name] = s >= thr
            PP[name] = per_participant(alerts[name])
            m = metrics(PP[name], parts)
            row[name] = {k: round(float(v), 3) for k, v in m.items()}
            row[name]["point_recall"] = round(float(alerts[name][y == 1].mean()), 3)
        boots = {k: [] for k in ("precision", "alerts_per_day", "episodes_anticipated")}
        for _ in range(2000):
            bp = rng.choice(parts, len(parts), replace=True)
            mm, mp = metrics(PP["model"], bp), metrics(PP["persistence"], bp)
            for k in boots: boots[k].append(mm[k] - mp[k])
        row["difference_model_minus_persistence"] = {
            k: {"diff": round(row["model"][k] - row["persistence"][k], 3),
                "lo": round(float(np.percentile(v, 2.5)), 3), "hi": round(float(np.percentile(v, 97.5)), 3)}
            for k, v in boots.items()}
        R["levels"].append(row)
        print(json.dumps(row))
    (rc.OUT / "practical_comparison.json").write_text(json.dumps(R, indent=1))
    print("eligible onsets:", R["eligible_onsets"], " participant-days:", R["participant_days"])


def table_v_training_thresholds():
    """Table V check with deployable thresholds: thresholds set on training participants only.

Same metrics and eligible onsets as practical_comparison.py, but for each outer fold
(GroupKFold(5), as for the out-of-fold scores) the alert threshold is the score that flags a
share r of the training participants' onset-preceding forecast points:
  model        inner GroupKFold(4) out-of-fold scores within the training participants
  persistence  the training participants' SNS index
The threshold is then applied to the held-out participants' scores, so recall is only
approximately r. Differences (model minus persistence) get 95% participant-bootstrap intervals
(2,000 resamples, thresholds held fixed) and Bonferroni-adjusted intervals over 12 comparisons
(3 metrics x 4 levels).
Run: python3 practical_comparison_trainthr.py   -> outputs/practical_comparison_trainthr.json
    """
    S = matched_recall_setup()
    d = S.d
    y = S.y
    scores = S.scores
    w = S.w
    pdays_by_p = S.pdays_by_p
    onsets = S.onsets
    on_pid = S.on_pid
    per_participant = S.per_participant
    metrics = S.metrics
    LEVELS = S.LEVELS
    HORIZON = S.HORIZON

    X = d[pp.SNS].to_numpy(float)
    g = d["Participant"].to_numpy()
    sns = d["SNSindex"].to_numpy(float)
    folds = list(GroupKFold(5).split(X, y, g))

    inner = {}                                     # outer fold -> inner out-of-fold model scores
    for k, (tr, te) in enumerate(folds):
        o = np.zeros(len(tr))
        for itr, ite in GroupKFold(4).split(X[tr], y[tr], g[tr]):
            o[ite] = logit().fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])[:, 1]
        inner[k] = o

    ALPHA_B = 0.05 / 12
    rng = np.random.default_rng(2026)
    parts = np.unique(d.Participant)
    R = {"eligible_onsets": len(onsets), "participant_days": int(pdays_by_p.sum()),
         "threshold_rule": "training participants only (inner GroupKFold(4) for the model)", "levels": []}
    for r in LEVELS:
        row = {"recall_target": r}
        PP = {}
        for name, s in scores.items():
            alert = np.zeros(len(y), bool)
            for k, (tr, te) in enumerate(folds):
                train_scores = inner[k] if name == "model" else sns[tr]
                thr = np.quantile(train_scores[y[tr] == 1], 1 - r)
                alert[te] = s[te] >= thr
            PP[name] = per_participant(alert)
            m = metrics(PP[name], parts)
            row[name] = {k: round(float(v), 3) for k, v in m.items()}
            row[name]["point_recall"] = round(float(alert[y == 1].mean()), 3)
        boots = {k: [] for k in ("precision", "alerts_per_day", "episodes_anticipated")}
        for _ in range(2000):
            bp = rng.choice(parts, len(parts), replace=True)
            mm, mp = metrics(PP["model"], bp), metrics(PP["persistence"], bp)
            for k in boots: boots[k].append(mm[k] - mp[k])
        row["difference_model_minus_persistence"] = {
            k: {"diff": round(row["model"][k] - row["persistence"][k], 3),
                "lo": round(float(np.percentile(v, 2.5)), 3), "hi": round(float(np.percentile(v, 97.5)), 3),
                "lo_bonf12": round(float(np.percentile(v, 100 * ALPHA_B / 2)), 3),
                "hi_bonf12": round(float(np.percentile(v, 100 * (1 - ALPHA_B / 2))), 3)}
            for k, v in boots.items()}
        R["levels"].append(row)
        print(json.dumps(row))
    (rc.OUT / "practical_comparison_trainthr.json").write_text(json.dumps(R, indent=1))


def alert_policy(argv=None):
    """Section V-E — can alert precision ("alerts correct") be raised by the alert POLICY,
without changing the model?

Policies (all use the same out-of-fold SNS-logistic scores, leak-free):
  global      one threshold for everyone (current deck numbers)
  refractory  global threshold, but no new alert within 15 min of the previous one
  personal    each person's threshold = a quantile of THEIR OWN PAST scores
              (expanding; global threshold until they have 24 past decision points)
  personal+refractory

Fair comparison: every policy is tuned to the same overall alert budget as the
global policy at 30% recall. We report:
  precision        share of alerts followed by an onset within 10 min
  episode recall   share of onsets that got >= 1 alert in the 10 min before
  alerts / calm h
Participant-bootstrap 95% CI for the precision difference vs global.

Run:  python3 alert_policy.py [exit_thr]      e.g. 0.8 for the hysteresis rule
    """
    argv = list(argv) if argv is not None else ['']
    SNS = ["SNSindex", "sns_delta_15min", "sns_z_past", "streak"]
    MIN_PAST = 24          # past decision points before a personal threshold is used
    REFRACT_MIN = 15
    rng = np.random.default_rng(42)

    def load(exit_thr):
        w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
        w0["dt"] = pd.to_datetime(w0["dt"])
        w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
        w = rc.rebuild(w0, exit_thr)
        d = rc.decision_points(w).sort_values(["Participant", "dt"]).reset_index(drop=True)
        d["p"] = oof(d, SNS)
        # onset id: for each positive decision point, the onset it precedes
        onset_time = {}
        for pid, g in w.groupby("Participant", sort=False):
            g = g.sort_values("dt").reset_index(drop=True)
            st, gaps = g["state"].to_numpy(), g["gap_min"].to_numpy()
            on = np.zeros(len(g), bool)
            i = 0
            while i < len(g):
                if st[i] != 1:
                    i += 1; continue
                j = i + 1
                while j < len(g) and st[j] == 1 and gaps[j] <= rc.GAP:
                    j += 1
                if j - i >= rc.ENTER:
                    on[i] = True
                i = j
            onset_time[pid] = g["dt"].to_numpy()[on]
        oid = []
        for pid, t, y in zip(d["Participant"], d["dt"].to_numpy(), d["target"]):
            if y == 1:
                ts = onset_time[pid]
                nxt = ts[(ts > t) & (ts <= t + np.timedelta64(10, "m"))]
                oid.append(f"{pid}|{nxt[0]}" if len(nxt) else None)
            else:
                oid.append(None)
        d["onset_id"] = oid
        return d

    def personal_thresholds(d, q, thr_global):
        thr = np.full(len(d), thr_global)
        for _, idx in d.groupby("Participant").groups.items():
            idx = np.asarray(idx)
            p = d.loc[idx, "p"].to_numpy()
            for k in range(MIN_PAST, len(idx)):
                thr[idx[k]] = np.quantile(p[:k], q)   # strictly past scores
        return thr

    def apply_refractory(d, alert):
        out = alert.copy()
        for _, idx in d.groupby("Participant").groups.items():
            last = None
            for i in idx:
                if not alert[i]:
                    continue
                t = d.at[i, "dt"]
                if last is not None and (t - last).total_seconds() < REFRACT_MIN * 60:
                    out[i] = False
                else:
                    last = t
        return out

    def metrics(d, alert, mask=None):
        m = np.ones(len(d), bool) if mask is None else mask
        y, a = d["target"].to_numpy()[m], alert[m]
        on = d["onset_id"][m]
        all_on = set(on.dropna())
        caught = set(on[a].dropna())
        return {"precision": float(y[a].mean()) if a.sum() else np.nan,
                "episode_recall": len(caught) / max(len(all_on), 1),
                "alerts_per_calm_h": float(a.sum() / m.sum() * 12), "n_alerts": int(a.sum())}

    def boot_prec_diff(d, a1, a0):
        people = d["Participant"].unique()
        idx = {p: np.where(d["Participant"].to_numpy() == p)[0] for p in people}
        y = d["target"].to_numpy()
        D = []
        for _ in range(1000):
            s = np.concatenate([idx[p] for p in rng.choice(people, len(people))])
            if a1[s].sum() and a0[s].sum():
                D.append(y[s][a1[s]].mean() - y[s][a0[s]].mean())
        return [round(float(v), 3) for v in np.percentile(D, [2.5, 97.5])]

    def main():
        exit_thr = float(argv[1]) if len(argv) > 1 else None
        d = load(exit_thr)
        y, p = d["target"].to_numpy(), d["p"].to_numpy()
        thr_g = np.quantile(p[y == 1], 0.7)            # 30% point-level recall
        a_g = p >= thr_g
        budget = a_g.mean()

        # tune each policy to the same alert budget
        def tune(make):
            lo, hi = 0.0, 1.0
            for _ in range(30):
                mid = (lo + hi) / 2
                a = make(mid)
                if a.mean() > budget:
                    lo = mid
                else:
                    hi = mid
            return make((lo + hi) / 2)

        a_ref = tune(lambda t: apply_refractory(d, p >= np.quantile(p, t)))
        a_per = tune(lambda q: p >= personal_thresholds(d, q, np.quantile(p, q)))
        a_pr = tune(lambda q: apply_refractory(d, p >= personal_thresholds(d, q, np.quantile(p, q))))

        R = {"rule": "hysteresis exit<%s" % exit_thr if exit_thr else "standard >1.0",
             "n": int(len(d)), "base_rate": round(float(y.mean()), 4)}
        for name, a in (("global", a_g), ("refractory", a_ref), ("personal", a_per), ("personal+refractory", a_pr)):
            m = metrics(d, a)
            m = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
            if name != "global":
                m["precision_diff_vs_global_CI"] = boot_prec_diff(d, a, a_g)
            R[name] = m
            print(name, m, flush=True)
        tag = "hyst%s" % exit_thr if exit_thr else "standard"
        (rc.OUT / f"alert_policy_{tag}.json").write_text(json.dumps(R, indent=1))

    main()


def alert_rules():
    """Alternative alert rules (Section V-E), standard episode rule."""
    alert_policy([""])


def alert_rules_hysteresis():
    """Alternative alert rules under the hysteresis episode rule (Section VI-A)."""
    alert_policy(["", "0.8"])


def calibration():
    """Alert lead time and calibration (final data, same environment as the paper).
Lead time: alerts = decision points whose pooled out-of-fold score is at or above the threshold giving
30% recall. For every onset that follows >= 15 min of calm, the earliest alert in the 30 min before the
onset (within the same uninterrupted calm stretch) gives the lead time.
Calibration: nested isotonic calibrated probabilities (fit on training participants only); calibration
slope and intercept from a logistic recalibration of the outcome on logit(p); observed vs predicted by quintile.
    """
    warnings.filterwarnings("ignore")

    w, d = pp.data()
    d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
    y = d["target"].to_numpy(); p = oof(d, pp.SNS)
    prec, rec, thr = precision_recall_curve(y, p)
    k = np.where(rec[:-1] >= 0.30)[0][-1]; t30 = thr[k]
    d["alert"] = p >= t30
    R = {"threshold_precision": round(float(prec[k]), 3)}
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    leads, warned, n_on = [], 0, 0
    for pid, q in w.groupby("Participant"):
        st, gp, t = q["state"].to_numpy(), q["gap_min"].to_numpy(), q["dt"].to_numpy()
        dq = d[d.Participant == pid]
        for i in range(1, len(st)):
            if not (st[i] == 1 and st[i-1] == 0 and gp[i] <= 10 and i + 1 < len(st) and st[i+1] == 1 and gp[i+1] <= 10):
                continue
            # onset after >= 15 min calm: previous window is a decision point
            prev = dq[(dq.dt == t[i-1])]
            if prev.empty: continue
            n_on += 1
            # same calm stretch: walk back while calm and no gap
            j = i - 1
            while j - 1 >= 0 and st[j-1] == 0 and gp[j] <= 10 and (t[i] - t[j-1]) <= np.timedelta64(30, "m"): j -= 1
            win = dq[(dq.dt >= t[j]) & (dq.dt < t[i]) & dq.alert]
            if len(win):
                warned += 1; leads.append((t[i] - win.dt.min().to_datetime64()) / np.timedelta64(1, "m"))
    leads = np.array(leads)
    R.update({"onsets_after_calm": n_on, "warned": warned, "warned_pct": round(100 * warned / n_on, 1),
              "lead_median": float(np.median(leads)), "lead_iqr": [float(x) for x in np.percentile(leads, [25, 75])],
              "lead_ge10_pct_of_warned": round(100 * float(np.mean(leads >= 10)), 1)})
    # calibration
    pc = np.clip(calibrated_oof(d), 1e-4, 1 - 1e-4)
    def slope_int(prob):
        z = np.log(prob / (1 - prob)).reshape(-1, 1)
        m = LogisticRegression(C=1e6, max_iter=2000).fit(z, y)
        return round(float(m.coef_[0][0]), 2), round(float(m.intercept_[0]), 2)
    R["calibrated_slope_intercept"] = slope_int(pc)
    R["raw_slope_intercept"] = slope_int(np.clip(p, 1e-4, 1 - 1e-4))
    q = pd.qcut(pc, 5, labels=False, duplicates="drop")
    R["calibrated_quintiles_pred_obs"] = [[round(float(pc[q == b].mean()), 3), round(float(y[q == b].mean()), 3)] for b in sorted(set(q))]
    R["raw_mean_pred_vs_obs"] = [round(float(p.mean()), 3), round(float(y.mean()), 3)]
    R["calibrated_mean_pred_vs_obs"] = [round(float(pc.mean()), 3), round(float(y.mean()), 3)]
    (rc.OUT / "leadtime_calibration.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))



STEPS = ['table_v', 'table_v_training_thresholds', 'alert_rules', 'alert_rules_hysteresis', 'calibration']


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
