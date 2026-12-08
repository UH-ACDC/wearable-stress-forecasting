"""Section VII-B: where the pooled gain sits, participants vs participant-days.
Run: python3 who_vs_when.py
"""
from __future__ import annotations

import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm, rankdata
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers


def who_vs_when():
    """Where the pooled gain sits: participants vs participant-days (Section VII-B, "Who Versus When").
(1) Between-within (Mundlak) decomposition at participant and participant-day level:
    each score split into unit mean (between) and deviation (within).
    - between AUPRC: pooled AUPRC when every forecast point gets its unit's mean score
    - Spearman of unit mean score vs unit onset rate
    - LR contribution of the between term in logistic y ~ between + within (rank-normalized scores)
(2) Differences model minus persistence, 95% participant-bootstrap CIs (1,000), predictions fixed.
Run: python3 who_vs_when.py -> outputs/who_when.json
    """
    warnings.filterwarnings("ignore")

    w, d = pp.data()
    d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
    y = d["target"].to_numpy()
    S = {"model": oof(d, pp.SNS), "persistence": d["SNSindex"].to_numpy(float)}
    S = {k: norm.ppf((rankdata(v) - 0.5) / len(v)) for k, v in S.items()}   # comparable scale
    pid = d.Participant.to_numpy()
    day = (d.Participant.astype(str) + "|" + d.dt.dt.date.astype(str)).to_numpy()
    print("points", len(y), "participants", len(np.unique(pid)), "participant-days", len(np.unique(day)))

    def ll(Xm, yy):
        m = LogisticRegression(C=1e6, max_iter=1000).fit(Xm, yy); p = m.predict_proba(Xm)[:, 1]
        p = np.clip(p, 1e-9, 1 - 1e-9); return float(np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p)))

    def stats(idx, unit):
        yy, u = y[idx], unit[idx]; out = {}
        out["full_auprc"] = {k: ap(yy, v[idx]) for k, v in S.items()}
        df = pd.DataFrame({"u": u, "y": yy})
        rate = df.groupby("u").y.mean()
        for k, v in S.items():
            s = pd.Series(v[idx]); mu = s.groupby(u).transform("mean").to_numpy(); dev = v[idx] - mu
            out.setdefault("between_auprc", {})[k] = ap(yy, mu)
            um = s.groupby(u).mean()
            out.setdefault("spearman", {})[k] = spearmanr(um.loc[rate.index], rate).correlation
            lw = ll(dev[:, None], yy); lf = ll(np.c_[mu, dev], yy)
            out.setdefault("between_LR", {})[k] = 2 * (lf - lw)
        return out

    res = {}
    P = np.unique(pid); rng = np.random.default_rng(42); where = {p: np.where(pid == p)[0] for p in P}
    for lvl, unit in (("participant", pid), ("participant_day", day)):
        full = np.arange(len(y)); est = stats(full, unit)
        B = []
        for b in range(1000):
            draw = rng.choice(P, len(P)); idx = np.concatenate([where[p] for p in draw])
            # relabel units per draw so duplicated participants count as separate units
            rep = np.concatenate([np.full(len(where[p]), i) for i, p in enumerate(draw)])
            u = np.array([f"{r}|{x}" for r, x in zip(rep, unit[idx])])
            yy = y[idx]
            df = pd.DataFrame({"u": u, "y": yy}); rate = df.groupby("u").y.mean(); vals = {}
            for k, v in S.items():
                s = pd.Series(v[idx]); mu = s.groupby(u).transform("mean").to_numpy(); dev = v[idx] - mu
                um = s.groupby(u).mean()
                vals[k] = (ap(yy, v[idx]), ap(yy, mu), spearmanr(um.loc[rate.index], rate).correlation,
                           2 * (ll(np.c_[mu, dev], yy) - ll(dev[:, None], yy)))
            B.append([vals["model"][i] - vals["persistence"][i] for i in range(4)])
            if b % 200 == 0: print(lvl, b, flush=True)
        B = np.array(B); names = ["full_auprc", "between_auprc", "spearman", "between_LR"]
        res[lvl] = {n: {"model": est[n]["model"], "persistence": est[n]["persistence"],
                        "diff": est[n]["model"] - est[n]["persistence"],
                        "ci": [float(np.nanpercentile(B[:, i], 2.5)), float(np.nanpercentile(B[:, i], 97.5))]}
                    for i, n in enumerate(names)}
        res[lvl]["n_units"] = int(len(np.unique(unit)))
    json.dump(res, open(rc.OUT / "who_when.json", "w"), indent=1, default=float)
    for lvl, r in res.items():
        print("\n==", lvl, "units", r["n_units"])
        for n in ["full_auprc", "between_auprc", "spearman", "between_LR"]:
            x = r[n]; print(f"{n:14s} model {x['model']:.3f}  pers {x['persistence']:.3f}  diff {x['diff']:+.3f}  CI {x['ci'][0]:+.3f} to {x['ci'][1]:+.3f}")



STEPS = ['who_vs_when']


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
