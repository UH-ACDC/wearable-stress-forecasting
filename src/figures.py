"""Figures 1, 3 and 4, drawn from the saved results and windows (outputs/figures_bold/).
Run: python3 figures.py   (after the analysis files)
"""
from __future__ import annotations

import json
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import warnings
from sklearn.metrics import average_precision_score as ap, precision_recall_curve

import common
from common import *  # noqa: F401,F403  shared helpers and constants
rc = pp = ra = common  # the scripts' original module names for the shared helpers
import matplotlib
matplotlib.use("Agg")


def fig4d_practical_comparison():
    """Fig. 4(d): precision against alerts per day for the SNS-Trajectory model and the persistence
baseline at matched recall (20-50%). Reads outputs/practical_comparison.json.
    """
    R = json.loads((rc.OUT / "practical_comparison.json").read_text())
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.labelweight": "bold", "font.weight": "bold",
                         "axes.linewidth": 1.4, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    fig, ax = plt.subplots(figsize=(7.6, 5.6), dpi=200)
    for key, lab, col, mk in (("model", "SNS-Trajectory model", "#3E7C78", "o"), ("persistence", "Persistence baseline", "#8A969D", "s")):
        xs = [L[key]["alerts_per_day"] for L in R["levels"]]; ys = [100 * L[key]["precision"] for L in R["levels"]]
        ax.plot(xs, ys, mk + "-", color=col, lw=2.6, ms=9, label=lab)
        if key == "model":
            for L, x_, y_ in zip(R["levels"], xs, ys):
                ax.annotate(f"{int(100*L['recall'])}% recall", (x_, y_), xytext=(8, 6), textcoords="offset points", fontsize=11, color="#2C5E5A")
    ax.set_xlabel("Alerts per participant-day"); ax.set_ylabel("Precision (%)")
    ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(rc.OUT / "figures_bold" / "fig3d_practical_comparison.png", facecolor="white")
    print("saved")


def figs_1_3_4ab():
    """Paper figures in a bold, high-legibility style (final 47-participant data).
    """
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "axes.labelweight": "bold", "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 13, "axes.linewidth": 1.6, "lines.linewidth": 2.6,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "font.weight": "bold"})
    INK, CALM, STRESS, GREY = "#1E2A3A", "#3E7C78", "#D2553F", "#8A969D"
    OUT = rc.OUT / "figures_bold"; OUT.mkdir(exist_ok=True)
    w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False); w0["dt"] = pd.to_datetime(w0["dt"])
    w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
    w = rc.rebuild(w0, None).sort_values(["Participant", "dt"]).reset_index(drop=True)

    def onsets(q):
        st, gp = q["state"].to_numpy(), q["gap_min"].to_numpy()
        return [i for i in range(len(st)) if st[i] == 1 and (i == 0 or st[i-1] == 0 or gp[i] > 10)
                and i + 1 < len(st) and st[i+1] == 1 and gp[i+1] <= 10]

    def shade(ax, q):
        st = q["state"].to_numpy(); t = q["dt"].to_numpy()
        for i in range(len(st)):
            if st[i] == 1: ax.axvspan(t[i], t[i] + np.timedelta64(5, "m"), color=STRESS, alpha=0.13, lw=0)

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25)

    # ---- Fig 1a: example trace
    q = w[(w.Participant == "T014") & (w.dt.dt.date == pd.Timestamp("2024-04-04").date())]
    fig, ax = plt.subplots(figsize=(15, 4.0), dpi=200)
    shade(ax, q)
    for t, v in segments(q["dt"], q["SNSindex"], 10.5): ax.plot(t, v, color=INK)
    o = onsets(q); ax.scatter(q["dt"].iloc[o], q["SNSindex"].iloc[o], s=110, color=STRESS, zorder=5, label=f"Stress onset (n = {len(o)})")
    ax.axhline(1.0, color=INK, ls=":", lw=2); ax.set_ylabel("SNS index"); ax.set_xlabel("Time of day")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M")); ax.legend(frameon=False, loc="upper right"); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig1_example_trace.png", facecolor="white"); plt.close(fig)

    # ---- Fig 2a/2b: autocorrelation
    def acf_series(x, maxlag=12):
        x = pd.Series(x).dropna().to_numpy(); x = x - x.mean(); v = (x * x).sum()
        return np.array([1.0] + [(x[:-k] * x[k:]).sum() / v if len(x) > k + 5 else np.nan for k in range(1, maxlag + 1)])
    A = np.array([acf_series(g.SNSindex.to_numpy()) for _, g in w.groupby("Participant") if len(g) > 30])
    Ac = np.array([acf_series(g.loc[g.state == 0, "SNSindex"].to_numpy()) for _, g in w.groupby("Participant") if (g.state == 0).sum() > 30])
    lags = np.arange(0, 61, 5)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)
    for M, lab, col, mk, ls in ((A, "All windows", "#4C72B0", "o", "-"), (Ac, "Calm windows only", "#DD8452", "s", "--")):
        mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
        ax.plot(lags, mu, marker=mk, ls=ls, color=col, label=lab, ms=7); ax.fill_between(lags, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
    ax.axhline(0, color="grey", lw=1); ax.set_xlabel("Lag (minutes)"); ax.set_ylabel("Autocorrelation"); ax.legend(frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig2a_acf_by_lag.png", facecolor="white"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)
    ax.hist(A[:, 1], bins=12, color="#4C72B0", alpha=0.8, label="5-min lag"); ax.hist(A[:, 3], bins=12, color="#DD8452", alpha=0.65, label="15-min lag")
    ax.set_xlabel("Per-participant autocorrelation"); ax.set_ylabel("Participants"); ax.legend(frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig2b_acf_per_person.png", facecolor="white"); plt.close(fig)

    # ---- Fig 2c: pre-onset trajectory
    wl = ra.load(); X, y, g = ra.sequences(wl, ["SNSindex"]); S = X[:, :, 0]; t = np.arange(-55, 1, 5)
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10.7, 5.2), dpi=200)
    for lab, m, col in (("Stress onset within 10 min", y == 1, STRESS), ("No stress onset within 10 min", y == 0, CALM)):
        mu = S[m].mean(0); people = np.unique(g[m]); idx = {p: np.where(m & (g == p))[0] for p in people}
        B = np.array([S[np.concatenate([idx[p] for p in rng.choice(people, len(people))])].mean(0) for _ in range(500)])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        ax.plot(t, mu, "-o", color=col, ms=7, label=f"{lab} (n = {int(m.sum()):,})"); ax.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
    ax.axhline(1.0, color=INK, ls=":", lw=2); ax.text(-30, 1.04, "Stress threshold (1.0)", fontsize=13, color=INK, fontweight="bold")
    ax.axvspan(-10, 0, color="#E6EFEE", zorder=0); ax.text(-5, 1.16, "calm period", fontsize=12, color="#5E6B73", ha="center", va="top")
    ax.set_xlabel("Minutes before the forecast point"); ax.set_ylabel("Mean SNS index (95% CI)"); ax.set_ylim(-0.35, 1.22)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.45)); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig5_preonset_matched.png", facecolor="white"); plt.close(fig)

    # ---- Fig 3a/3b: representative day (same rule as fig_timeline)
    risk = {}
    for mins in (10, 30):
        rc.H = mins // 5; dd = rc.decision_points(rc.rebuild(w0, None)); dd["p"] = calibrated_oof(dd); risk[mins] = dd
    rc.H = 2
    w["day"] = w["dt"].dt.floor("D"); d10 = risk[10].copy(); d10["day"] = d10["dt"].dt.floor("D"); med = ap(d10["target"], d10["p"])
    rows = []
    for (pid, day), qq in d10.groupby(["Participant", "day"]):
        full = w[(w.Participant == pid) & (w.day == day)]; span = (full.dt.max() - full.dt.min()).total_seconds() / 3600; k = int(qq.target.sum())
        if 3 <= k and len(qq) >= 30 and span >= 8 and 0 < k < len(qq): rows.append((abs(ap(qq.target, qq.p) - med), pid, day))
    rows.sort(); _, pid, day = rows[0]; print("rule picks", pid, day.date())
    if os.environ.get("FORCE_DAY"): pid, day = os.environ["FORCE_DAY"].split(","); day = pd.Timestamp(day); print("forced", pid, day.date())
    full = w[(w.Participant == pid) & (w.day == day)].sort_values("dt")
    xl = (full.dt.min() - pd.Timedelta("20min"), full.dt.max() + pd.Timedelta("20min"))
    o = onsets(full)
    fig, ax = plt.subplots(figsize=(15, 4.2), dpi=200)
    shade(ax, full)
    for tt, v in segments(full["dt"], full["SNSindex"], 10.5): ax.plot(tt, v, color=INK)
    ax.scatter(full["dt"].iloc[o], full["SNSindex"].iloc[o], s=110, color=STRESS, zorder=5, label="Stress onset")
    ax.axhline(1.0, color=INK, ls=":", lw=2); ax.set_ylabel("SNS index"); ax.set_xlim(*xl)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M")); ax.legend(frameon=False, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig3a_day_sns.png", facecolor="white"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(15, 4.2), dpi=200)
    for tt in full["dt"].iloc[o]: ax.axvline(tt, color=STRESS, lw=1.6, alpha=0.7)
    for mins, col, lab in ((30, "#9CC3BE", "P(onset within 30 min)"), (10, CALM, "P(onset within 10 min)")):
        r = risk[mins][(risk[mins].Participant == pid) & (risk[mins].dt.dt.floor("D") == day)].sort_values("dt")
        first = True
        for tt, v in segments(r["dt"], r["p"], 5.5):
            ax.plot(tt, v, color=col, lw=3, label=lab if first else None); first = False
        b = float(risk[mins]["target"].mean()); ax.axhline(b, color=col, ls="--", lw=1.6)
        ax.text(xl[1] - pd.Timedelta("5min"), b + 0.008, f"base rate {b:.1%}", fontsize=12, color=col, fontweight="bold", ha="right")
    ax.set_ylabel("Calibrated probability"); ax.set_xlabel("Time of day"); ax.set_xlim(*xl); ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M")); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2); style(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig3b_day_risk.png", facecolor="white"); plt.close(fig)
    print("done")


def fig4c_calibration():
    """Fig. 4(c): calibration plot. (The lead-time panel it also writes, fig3d_leadtime.png, is from an earlier draft
that used a 30-minute look-back; the paper's Fig. 4(d) and lead times come from practical_comparison.py.)
    """
    warnings.filterwarnings("ignore")
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "axes.labelweight": "bold", "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 13, "axes.linewidth": 1.6, "lines.linewidth": 2.6, "font.weight": "bold"})
    CALM, GREY, STRESS, INK = "#3E7C78", "#8A969D", "#D2553F", "#1E2A3A"
    w, d = pp.data(); d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
    y = d["target"].to_numpy(); g = d["Participant"].to_numpy(); p = oof(d, pp.SNS); pc = np.clip(calibrated_oof(d), 1e-4, 1)
    # ---- calibration: deciles of predicted risk, participant-bootstrap 95% CI of the observed rate
    def bins(prob, nb=10):
        q = pd.qcut(prob, nb, labels=False, duplicates="drop"); return q
    rng = np.random.default_rng(7); P = np.unique(g); idx = {k: np.where(g == k)[0] for k in P}
    def curve(prob):
        q = bins(prob); xs, ys, lo, hi = [], [], [], []
        B = [np.concatenate([idx[k] for k in rng.choice(P, len(P))]) for _ in range(300)]
        for b in sorted(set(q)):
            m = q == b; xs.append(prob[m].mean()); ys.append(y[m].mean())
            bs = [y[bb][q[bb] == b].mean() for bb in B if (q[bb] == b).any()]
            lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        return np.array(xs), np.array(ys), np.array(lo), np.array(hi)
    # ---- lead times (same rule as leadtime_calibration.py)
    prec, rec, thr = precision_recall_curve(y, p); t30 = thr[np.where(rec[:-1] >= 0.30)[0][-1]]; d["alert"] = p >= t30
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True); leads = []; n_on = 0
    for pid, q in w.groupby("Participant"):
        st, gp, t = q["state"].to_numpy(), q["gap_min"].to_numpy(), q["dt"].to_numpy(); dq = d[d.Participant == pid]
        for i in range(1, len(st)):
            if not (st[i] == 1 and st[i-1] == 0 and gp[i] <= 10 and i + 1 < len(st) and st[i+1] == 1 and gp[i+1] <= 10): continue
            if dq[dq.dt == t[i-1]].empty: continue
            n_on += 1; j = i - 1
            while j - 1 >= 0 and st[j-1] == 0 and gp[j] <= 10 and (t[i] - t[j-1]) <= np.timedelta64(30, "m"): j -= 1
            win = dq[(dq.dt >= t[j]) & (dq.dt < t[i]) & dq.alert]
            if len(win): leads.append(int((t[i] - win.dt.min().to_datetime64()) / np.timedelta64(1, "m")))
    leads = np.array(leads)

    f1, a1 = plt.subplots(figsize=(7.6, 5.6), dpi=200)
    f2, a2 = plt.subplots(figsize=(7.6, 5.6), dpi=200)
    # (c) calibration (log-log would distort; use linear up to the max)
    xs, ys, lo, hi = curve(pc)
    a1.plot([0, 0.3], [0, 0.3], color=GREY, ls="--", lw=2, label="Perfect calibration")
    a1.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o-", color=CALM, ms=8, capsize=4, label="Calibrated model")
    a1.set_xlim(0, 0.3); a1.set_ylim(0, 0.3)
    a1.set_xlabel("Predicted probability of onset"); a1.set_ylabel("Observed onset rate")
    a1.text(0.29, 0.02, "Each point: one tenth of decision points\n(bars: 95% participant-bootstrap range)", ha="right", fontsize=12, color="#5E6B73")
    a1.legend(frameon=False, loc="upper left"); a1.grid(alpha=0.25); a1.spines[["top", "right"]].set_visible(False)
    # (d) lead time
    vals, counts = np.unique(leads, return_counts=True)
    a2.bar(vals, counts, width=3.6, color=CALM)
    for v, c in zip(vals, counts): a2.text(v, c + 1.5, f"{c}", ha="center", fontsize=13, fontweight="bold")
    a2.set_xticks(vals); a2.set_xlabel("Minutes from first alert to onset"); a2.set_ylabel("Warned onsets")
    a2.text(0.98, 0.95, f"{len(leads)} of {n_on} onsets warned ({100*len(leads)/n_on:.0f}%)\nmedian lead {np.median(leads):.0f} min",
            transform=a2.transAxes, ha="right", va="top", fontsize=13, fontweight="bold")
    a2.grid(alpha=0.25, axis="y"); a2.spines[["top", "right"]].set_visible(False)
    f1.tight_layout(); f1.savefig(rc.OUT / "figures_bold" / "fig3c_calibration.png", facecolor="white")
    f2.tight_layout(); f2.savefig(rc.OUT / "figures_bold" / "fig3d_leadtime.png", facecolor="white")
    print("leads", dict(zip(vals.tolist(), counts.tolist())), "max raw", round(float(p.max()), 2))



STEPS = ['fig4d_practical_comparison', 'figs_1_3_4ab', 'fig4c_calibration']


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
