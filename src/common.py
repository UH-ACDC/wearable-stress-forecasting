"""Shared code used by every analysis file: settings, cohort rules, window construction,
forecast points, the SNS-Trajectory model, participant-level metrics and bootstrap helpers.

Nothing here runs on import except creating constants; the analysis files call these functions.
Two bootstrap counts are used, as in the paper: N_BOOT = 1,000 for pooled contrasts (boot_diff)
and N_BOOT_MACRO = 2,000 for participant-macro metrics (summarize, paired).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
import sys

# the original module names (rc, pp, ra) are kept as aliases of this module
rc = pp = ra = sys.modules[__name__]


# ==================================================================================================
# Paths and fixed settings  (formerly config.py)
# ==================================================================================================
ROOT = Path(__file__).resolve().parent            # src/
REPO = ROOT.parent                                 # repository root
FILES_DIR = ROOT
CSV_PATH = REPO / "data" / "Activity_Stress_data_N46.csv"
OUT = REPO / "outputs"
FIG = OUT / "figures"

SEQ_LEN = 12                 # 60 min lookback (12 × 5 min)
HORIZONS_MIN = (5, 10, 15)   # primary classification horizons
EXTRA_HORIZONS_MIN = (30,)   # longer look-ahead for "when" analysis
N_SPLITS = 5                 # participant-level GroupKFold
SEED = 42
MIN_NS_STREAK = 3            # ≥15 min No-Stress before we ask
EPISODE_ENTER = 2            # ≥10 min sustained SNS Stress = onset
GAP_MINOR_MIN = 10.0

# Feature packs (PI: recent SNS evolution + other available variables)
FEAT_SNS_ONLY = [
    "SNSindex",
    "sns_delta_15min",
    "sns_z_person",
    "ns_streak",
]
FEAT_NO_SNS = [
    "HR",
    "hr_delta_15min",
    "hr_z_person",
    "Cadence",
    "Speed",
    "is_work",
    "is_driving",
    "hour_sin",
    "hour_cos",
    "ns_streak",
]
FEAT_FULL = [
    "SNSindex",
    "sns_delta_15min",
    "sns_z_person",
    "HR",
    "hr_delta_15min",
    "hr_z_person",
    "Cadence",
    "Speed",
    "is_work",
    "is_driving",
    "hour_sin",
    "hour_cos",
    "ns_streak",
]

FEATURE_SETS = {
    "full": FEAT_FULL,
    "sns_only": FEAT_SNS_ONLY,
    "no_sns": FEAT_NO_SNS,
}


# ==================================================================================================
# Cohort inclusion rules (Section III)  (formerly cohort_prepare.py)
# ==================================================================================================
MIN_PARTICIPANT_ROWS = 25  # was 30; 25 keeps T011 (25 labeled SNS windows)

# Cohort switches (defaults reproduce the study cohort: 22,202 windows, 47 people)
APPLY_PROFESSION_FILTER = False   # True = old HP/SP-only filter (drops 173 T032 windows -> 22,029)
APPLY_MIN_WINDOWS_FILTER = False  # True = drop participants with < MIN_PARTICIPANT_ROWS windows
DAY_ORDER = ["CD", "ND", "WD1", "WD2"]
WORKDAYS = {"WD1", "WD2", "CD"}
ACTIVITY_ORDER = ["Work", "NonWork", "Driving"]

ALIGNED_ROOT = Path("aligned_outputs")
COHORT_DIR = ALIGNED_ROOT / "cohort"

def parse_dt(date_col, time_col):
    dt = pd.to_datetime(time_col, errors="coerce")
    if dt.notna().any():
        return dt
    return pd.to_datetime(
        date_col.astype(str) + " " + time_col.astype(str), errors="coerce"
    )

def _map_sns_label(series: pd.Series) -> pd.Series:
    """Map SNS_Stress codes to binary 0/1; unmapped -> NaN."""
    s = series.astype(str).str.strip().str.upper()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[s.isin({"NS", "0", "N", "NO", "FALSE"})] = 0.0
    out.loc[s.isin({"S", "1", "Y", "YES", "TRUE", "STRESS"})] = 1.0
    # numeric already
    num = pd.to_numeric(series, errors="coerce")
    out.loc[num == 0] = 0.0
    out.loc[num == 1] = 1.0
    return out

def load_aligned_cohort(csv_path: Path | str = CSV_PATH, track_steps: bool = False):
    """Return the canonical analysis dataframe (and optional filter audit)."""
    steps = []

    def _note(name, d):
        if track_steps:
            steps.append({
                "step": name,
                "n_windows": int(len(d)),
                "n_participants": int(d["Participant"].nunique()) if len(d) else 0,
            })

    path = Path(csv_path)
    d = pd.read_csv(path)
    _note("raw", d)

    # Datetime
    if "Date" in d.columns and "Time" in d.columns:
        d["dt"] = parse_dt(d["Date"], d["Time"])
    elif "dt" in d.columns:
        d["dt"] = pd.to_datetime(d["dt"], errors="coerce")
    else:
        raise ValueError("Need Date+Time or dt columns")

    d = d.dropna(subset=["dt", "Participant"]).copy()
    _note("drop_missing_dt_participant", d)

    # Profession is a participant-level attribute: fill rows where it is missing from the
    # same participant's other rows (fixes T032's 173 windows, which are SP elsewhere).
    if "Profession" in d.columns:
        d["Profession"] = d.groupby("Participant")["Profession"].transform(lambda s: s.ffill().bfill())
        _note("profession_filled_within_participant", d)
        if APPLY_PROFESSION_FILTER:
            d = d[d["Profession"].isin(["HP", "SP"])].copy()
            _note("profession_HP_SP", d)
        else:
            _note("profession_filter_off", d)

    # PA_Activity present
    if "PA_Activity" in d.columns:
        d = d[d["PA_Activity"].notna()].copy()
    _note("drop_missing_PA_Activity", d)

    # SNS label
    if "SNS_Stress" in d.columns:
        d["label"] = _map_sns_label(d["SNS_Stress"])
    elif "label" in d.columns:
        d["label"] = pd.to_numeric(d["label"], errors="coerce")
    else:
        raise ValueError("Need SNS_Stress or label")
    d = d[d["label"].isin([0, 1])].copy()
    d["label"] = d["label"].astype(int)
    _note("mapped_sns_label", d)

    # Participant size filter DISABLED for sensitivity (was MIN_PARTICIPANT_ROWS=25/30).
    # Keeps everyone with any mapped SNS label after upstream filters (incl. T011).
    if APPLY_MIN_WINDOWS_FILTER:
        counts = d.groupby("Participant").size()
        keep = counts[counts >= MIN_PARTICIPANT_ROWS].index
        d = d[d["Participant"].isin(keep)].copy()
        _note(f"min_{MIN_PARTICIPANT_ROWS}_windows", d)
    else:
        _note("min_windows_filter_off", d)

    # Day types
    if "Day" in d.columns:
        d = d[d["Day"].isin(DAY_ORDER)].copy()
    _note("day_types", d)

    # Activity_ML4
    if "Activity_ML4" in d.columns:
        d = d[d["Activity_ML4"].isin(ACTIVITY_ORDER)].copy()
    _note("activity_ml4", d)

    # Derived helpers
    d = d.sort_values(["Participant", "dt"]).reset_index(drop=True)
    d["calendar_date"] = d["dt"].dt.date
    d["hour"] = d["dt"].dt.hour + d["dt"].dt.minute / 60.0
    d["hour_int"] = d["dt"].dt.hour
    d["slot_5min"] = (d["dt"].dt.hour * 12 + d["dt"].dt.minute // 5).astype(int)
    if "Day" in d.columns:
        d["DayType"] = d["Day"].map(
            lambda x: "Workday" if x in WORKDAYS else ("Nonwork" if x == "ND" else str(x))
        )
        d["is_workday"] = d["Day"].isin(WORKDAYS).astype(int)
    else:
        d["DayType"] = "Unknown"
        d["is_workday"] = 0

    _note("final", d)

    if track_steps:
        return d, pd.DataFrame(steps)
    return d


# ==================================================================================================
# Five-minute windows, calm streaks, onsets and past-only z-scores  (formerly data.py)
# ==================================================================================================
# cohort_prepare lives one level up; imported lazily inside build_windows() so that
# make_sequences() and the z-score helpers work without it.

def _gap_minutes(ts_prev, ts_curr) -> float:
    return (ts_curr - ts_prev) / np.timedelta64(1, "m")

def _attach_gaps(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in df.sort_values("dt").groupby("Participant", sort=False):
        g = g.sort_values("dt").reset_index(drop=True)
        gaps = np.zeros(len(g))
        ts = g["dt"].to_numpy()
        for i in range(1, len(ts)):
            gaps[i] = _gap_minutes(ts[i - 1], ts[i])
        g["gap_min"] = gaps
        g["after_minor_gap"] = gaps > GAP_MINOR_MIN
        parts.append(g)
    return pd.concat(parts, ignore_index=True)

def _calm_streak(in_calm: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    streak = np.zeros(len(in_calm), dtype=int)
    for i in range(len(in_calm)):
        if not in_calm[i]:
            streak[i] = 0
            continue
        if i > 0 and gaps[i] > GAP_MINOR_MIN:
            streak[i] = 1
        else:
            streak[i] = streak[i - 1] + 1 if i > 0 else 1
    return streak

def _future_max(series: np.ndarray, gaps: np.ndarray, horizon: int) -> np.ndarray:
    n = len(series)
    out = np.full(n, np.nan)
    for i in range(n):
        end = i + horizon
        if end >= n:
            continue
        if any(gaps[j] > GAP_MINOR_MIN for j in range(i + 1, end + 1)):
            continue
        out[i] = np.nanmax(series[i + 1 : end + 1])
    return out

def _minutes_to_next_onset(onset: np.ndarray, gaps: np.ndarray, max_windows: int = 24) -> np.ndarray:
    """Minutes until next episode onset (NaN if none within max_windows or gap)."""
    n = len(onset)
    out = np.full(n, np.nan)
    for i in range(n):
        for k in range(1, max_windows + 1):
            j = i + k
            if j >= n:
                break
            if gaps[j] > GAP_MINOR_MIN:
                break
            if onset[j] == 1:
                out[i] = float(k * 5)
                break
    return out

def past_z(x: pd.Series) -> pd.Series:
    """Leak-free person z-score: each window is standardized with the mean/SD of that
    person's EARLIER windows only (expanding, includes the current window).
    Rows are assumed sorted by time within one participant."""
    x = pd.Series(np.asarray(x, dtype=float))
    mu = x.expanding(min_periods=2).mean()
    sd = x.expanding(min_periods=2).std(ddof=1).where(lambda v: v > 1e-6)
    z = (x - mu) / sd
    return z.where(x.isna(), z.fillna(0.0)).to_numpy()

def full_z(x: pd.Series) -> np.ndarray:
    """Original full-recording z-score. LEAKS future and test-fold data.
    Kept only as sns_z_full / hr_z_full for the leakage audit; never use as a feature."""
    x = pd.Series(np.asarray(x, dtype=float))
    sd = x.std(ddof=1)
    return ((x - x.mean()) / (sd if sd and np.isfinite(sd) and sd > 1e-6 else 1.0)).to_numpy()

def add_person_z(g: pd.DataFrame) -> pd.DataFrame:
    """sns_z_person / hr_z_person are past-only (leak-free) since the leakage fix.
    sns_z_full / hr_z_full hold the old full-recording version for the audit only."""
    g["sns_z_person"] = past_z(g["SNSindex"])
    g["hr_z_person"] = past_z(g["HR"])
    g["sns_z_full"] = full_z(g["SNSindex"])
    g["hr_z_full"] = full_z(g["HR"])
    return g

def add_history_flag(w: pd.DataFrame, seq_len: int = SEQ_LEN) -> pd.DataFrame:
    """history_ok = 1 when this window and the previous seq_len-1 rows of the same
    participant all have finite FEAT_FULL values: exactly the decision points
    make_sequences() can use. Every analysis filters on it so all reported numbers
    come from the same sample (8,779 calm points at the 10-min default)."""
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    fin = np.isfinite(w[FEAT_FULL].to_numpy(dtype=float)).all(axis=1).astype(int)
    w["history_ok"] = (pd.Series(fin).groupby(w["Participant"]).transform(
        lambda s: s.rolling(seq_len).sum()) == seq_len).astype(int)
    return w

def build_windows() -> pd.DataFrame:
    raw = load_aligned_cohort(CSV_PATH)
    need = [
        "Participant", "Profession", "Day", "dt", "HR", "label",
        "SNSindex", "SNSindexThreshold", "Cadence", "Speed", "Activity_ML4",
    ]
    for c in need:
        if c not in raw.columns and c not in ("Cadence", "Speed", "Activity_ML4", "Profession", "Day"):
            raise ValueError(f"Missing required column: {c}")

    w = raw.copy()
    w["dt"] = pd.to_datetime(w["dt"])
    w = _attach_gaps(w)
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)

    thr = pd.to_numeric(w.get("SNSindexThreshold", 1.0), errors="coerce").fillna(1.0)
    w["SNSindex"] = pd.to_numeric(w["SNSindex"], errors="coerce")
    w["HR"] = pd.to_numeric(w["HR"], errors="coerce")
    w["sns_stress"] = (w["SNSindex"] > thr).astype(int)
    # Sanity: threshold binary matches cohort label in this file
    agree = (w["sns_stress"] == w["label"].astype(int)).mean()
    if agree < 0.999:
        raise AssertionError(f"sns_stress vs label agreement too low: {agree:.4f}")

    act = w["Activity_ML4"].astype(str) if "Activity_ML4" in w.columns else pd.Series("Unknown", index=w.index)
    hour = w["dt"].dt.hour + w["dt"].dt.minute / 60.0
    w["is_work"] = (act == "Work").astype(float)
    w["is_driving"] = (act == "Driving").astype(float)
    w["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    w["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    w["Cadence"] = pd.to_numeric(w.get("Cadence", 0), errors="coerce").fillna(0.0)
    w["Speed"] = pd.to_numeric(w.get("Speed", 0), errors="coerce").fillna(0.0)

    parts = []
    for pid, g in w.groupby("Participant", sort=False):
        g = g.sort_values("dt").reset_index(drop=True)
        gaps = g["gap_min"].to_numpy()
        sns = g["sns_stress"].astype(bool).to_numpy()
        g["ns_streak"] = _calm_streak(~sns, gaps)

        g["sns_delta_15min"] = g["SNSindex"].diff(3)
        g["hr_delta_15min"] = g["HR"].diff(3)
        add_person_z(g)

        # Episode onset = FIRST window of a sustained Stress run
        # (run length >= EPISODE_ENTER, gaps break runs). Placing the flag on
        # the start window lets "onset within 5 min" be reachable from No-Stress.
        sns_int = sns.astype(int)
        onset = np.zeros(len(g), dtype=int)
        i = 0
        while i < len(g):
            if sns_int[i] != 1:
                i += 1
                continue
            j = i + 1
            while j < len(g) and sns_int[j] == 1 and gaps[j] <= GAP_MINOR_MIN:
                j += 1
            if (j - i) >= EPISODE_ENTER:
                onset[i] = 1
            i = j
        g["sns_episode_onset"] = onset
        g["minutes_to_next_onset"] = _minutes_to_next_onset(onset, gaps, max_windows=24)

        all_h = list(HORIZONS_MIN) + list(EXTRA_HORIZONS_MIN)
        for mins in all_h:
            h = mins // 5
            g[f"future_sns_onset_{mins}min"] = _future_max(onset.astype(float), gaps, h)
            g[f"future_sns_any_{mins}min"] = _future_max(g["sns_stress"].astype(float).to_numpy(), gaps, h)
        parts.append(g)

    return add_history_flag(pd.concat(parts, ignore_index=True))

def make_sequences(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    seq_len: int = SEQ_LEN,
    min_ns_streak: int = MIN_NS_STREAK,
    condition_no_stress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sequences ending in No-Stress calm (PI conditioning)."""
    X, y, groups, meta = [], [], [], []
    for pid, g in df.groupby("Participant", sort=False):
        g = g.sort_values("dt").reset_index(drop=True)
        feat = g[features].to_numpy(dtype=float)
        lab = g[target_col].to_numpy(dtype=float)
        ns = g["ns_streak"].to_numpy(dtype=float)
        stress_now = g["sns_stress"].to_numpy(dtype=int)
        ts = g["dt"].to_numpy()
        if len(g) < seq_len:
            continue
        for s in range(0, len(g) - seq_len + 1):
            e = s + seq_len
            if condition_no_stress:
                if stress_now[e - 1] != 0:
                    continue
                if not np.isfinite(ns[e - 1]) or ns[e - 1] < min_ns_streak:
                    continue
            tgt = lab[e - 1]
            if np.isnan(tgt):
                continue
            block = feat[s:e]
            if not np.isfinite(block).all():
                continue
            X.append(block)
            y.append(int(tgt))
            groups.append(pid)
            meta.append(ts[e - 1])
    if not X:
        return (
            np.empty((0, seq_len, len(features))),
            np.array([], dtype=int),
            np.array([]),
            np.array([]),
        )
    return np.stack(X), np.array(y, dtype=int), np.array(groups), np.array(meta)

def cohort_summary(w: pd.DataFrame) -> pd.DataFrame:
    rows = [{
        "n_windows": len(w),
        "n_participants": int(w["Participant"].nunique()),
        "sns_stress_rate": float(w["sns_stress"].mean()),
        "onset_rate": float(w["sns_episode_onset"].mean()),
        "pct_ns_streak_ge_min": float((w["ns_streak"] >= MIN_NS_STREAK).mean()),
        "n_onsets": int(w["sns_episode_onset"].sum()),
        "min_ns_streak": MIN_NS_STREAK,
        "episode_enter_windows": EPISODE_ENTER,
    }]
    return pd.DataFrame(rows)


# ==================================================================================================
# Stress state, forecast points, AR(1) baselines, pooled bootstrap  (formerly robustness_checks.py)
# ==================================================================================================
THR, GAP, SEQ_LEN, MIN_STREAK, ENTER, H = 1.0, 10.0, 12, 3, 2, 2   # H = 2 windows = 10 min
N_BOOT, N_SIM, SHRINK_K, SEED = 1000, 2000, 50.0, 42

COVARS = ["HR", "hr_delta_15min", "hr_z_person", "Cadence", "Speed",
          "is_work", "is_driving", "hour_sin", "hour_cos"]
COVARS_FULLZ = [c.replace("hr_z_person", "hr_z_full") for c in COVARS]   # leaky, audit only
COVARS_PAST = ["HR", "hr_delta_15min", "hr_z_past", "Cadence", "Speed",
               "is_work", "is_driving", "hour_sin", "hour_cos"]

# ----------------------------------------------------------------- labels
def stress_state(x: np.ndarray, gaps: np.ndarray, exit_thr: float | None) -> np.ndarray:
    """Standard rule (exit_thr=None): Stress iff x > THR.
    Hysteresis: enter when x > THR, stay until x < exit_thr. Gaps reset to the plain rule."""
    if exit_thr is None:
        return (x > THR).astype(int)
    s = np.zeros(len(x), dtype=int)
    for i in range(len(x)):
        if not np.isfinite(x[i]):
            s[i] = 0
        elif i == 0 or gaps[i] > GAP or s[i - 1] == 0:
            s[i] = int(x[i] > THR)
        else:
            s[i] = int(x[i] >= exit_thr)
    return s

def rebuild(w: pd.DataFrame, exit_thr: float | None) -> pd.DataFrame:
    parts = []
    for _, g in w.groupby("Participant", sort=False):
        g = g.sort_values("dt").reset_index(drop=True)
        x, gaps = g["SNSindex"].to_numpy(float), g["gap_min"].to_numpy(float)
        st = stress_state(x, gaps, exit_thr)
        n = len(g)
        streak = np.zeros(n, dtype=int)
        for i in range(n):
            if st[i]:
                continue
            streak[i] = 1 if (i == 0 or gaps[i] > GAP) else streak[i - 1] + 1
        onset = np.zeros(n, dtype=int)
        i = 0
        while i < n:
            if st[i] != 1:
                i += 1
                continue
            j = i + 1
            while j < n and st[j] == 1 and gaps[j] <= GAP:
                j += 1
            if j - i >= ENTER:
                onset[i] = 1
            i = j
        tgt = np.full(n, np.nan)
        for i in range(n - H):
            if (gaps[i + 1:i + H + 1] > GAP).any():
                continue
            tgt[i] = onset[i + 1:i + H + 1].max()
        # past-only (expanding) person z-score: no future, no test-fold leakage
        s = pd.Series(x)
        mu = s.expanding(min_periods=2).mean()
        sd = s.expanding(min_periods=2).std().where(lambda v: v > 1e-6)
        g["sns_z_past"] = ((s - mu) / sd).fillna(0.0).to_numpy()
        h = pd.Series(g["HR"].to_numpy(float))
        hmu, hsd = h.expanding(min_periods=2).mean(), h.expanding(min_periods=2).std().where(lambda v: v > 1e-6)
        g["hr_z_past"] = ((h - hmu) / hsd).fillna(0.0).to_numpy()
        g["state"], g["streak"], g["target"] = st, streak, tgt
        parts.append(g)
    return pd.concat(parts, ignore_index=True)

def decision_points(w: pd.DataFrame) -> pd.DataFrame:
    """Mirror make_sequences(): last window of a 12-window finite block, calm, streak >= 3."""
    feat = ["SNSindex", "sns_delta_15min", "sns_z_person"] + COVARS
    keep = []
    for _, g in w.groupby("Participant", sort=False):
        F = np.isfinite(g[feat].to_numpy(float)).all(axis=1).astype(int)
        ok = pd.Series(F).rolling(SEQ_LEN).sum().to_numpy() == SEQ_LEN
        m = ok & (g["state"].to_numpy() == 0) & (g["streak"].to_numpy() >= MIN_STREAK) \
            & np.isfinite(g["target"].to_numpy())
        keep.append(g[m])
    d = pd.concat(keep, ignore_index=True)
    d["target"] = d["target"].astype(int)
    return d

# ----------------------------------------------------------------- AR(1) baselines
def _pairs(w: pd.DataFrame, people) -> tuple[np.ndarray, np.ndarray]:
    """Consecutive (x_t, x_t+1) pairs starting from a calm window, no gap."""
    xs, ys = [], []
    for pid, g in w[w["Participant"].isin(people)].groupby("Participant", sort=False):
        x, gaps, st = g["SNSindex"].to_numpy(float), g["gap_min"].to_numpy(float), g["state"].to_numpy()
        m = (gaps[1:] <= GAP) & (st[:-1] == 0) & np.isfinite(x[:-1]) & np.isfinite(x[1:])
        xs.append(x[:-1][m]); ys.append(x[1:][m])
    return np.concatenate(xs), np.concatenate(ys)

def _ols(x, y):
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    a = y.mean() - b * x.mean()
    return a, b, np.std(y - a - b * x, ddof=2)

def onset_prob(x0, a, b, s, exit_thr, E):
    """P(onset within 2 windows) by simulating 3 AR(1) steps and applying the episode rule."""
    x0, a, b, s = (np.asarray(v, float)[:, None] for v in (x0, a, b, s))
    x1 = a + b * x0 + s * E[:, 0]
    x2 = a + b * x1 + s * E[:, 1]
    x3 = a + b * x2 + s * E[:, 2]
    stay = THR if exit_thr is None else exit_thr        # level needed to *remain* Stress
    on1 = (x1 > THR) & (x2 >= stay if exit_thr else x2 > THR)
    on2 = (x1 <= THR) & (x2 > THR) & (x3 >= stay if exit_thr else x3 > THR)
    return (on1 | on2).mean(axis=1)

def ar_scores(w: pd.DataFrame, d: pd.DataFrame, exit_thr) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    E = rng.standard_normal((N_SIM, 3))
    pooled, adaptive = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, d["target"], d["Participant"]):
        a0, b0, s0 = _ols(*_pairs(w, d["Participant"].iloc[tr].unique()))
        dte = d.iloc[te]
        pooled[te] = onset_prob(dte["SNSindex"], [a0] * len(te), [b0] * len(te), [s0] * len(te), exit_thr, E)
        # person-adaptive: expanding OLS on the test person's own past calm transitions
        A, B, S = np.full(len(te), a0), np.full(len(te), b0), np.full(len(te), s0)
        for pid in dte["Participant"].unique():
            g = w[w["Participant"] == pid].sort_values("dt").reset_index(drop=True)
            x, gaps, st = g["SNSindex"].to_numpy(float), g["gap_min"].to_numpy(float), g["state"].to_numpy()
            valid = np.r_[False, (gaps[1:] <= GAP) & (st[:-1] == 0) & np.isfinite(x[:-1]) & np.isfinite(x[1:])]
            xp, yp = np.r_[0, x[:-1]], x
            cs = lambda v: np.cumsum(np.where(valid, v, 0.0))
            n, sx, sy = cs(np.ones_like(x)), cs(xp), cs(yp)
            sxx, sxy, syy = cs(xp * xp), cs(xp * yp), cs(yp * yp)
            t_index = {t: i for i, t in enumerate(g["dt"])}
            rows = np.where(dte["Participant"].to_numpy() == pid)[0]
            for r in rows:
                i = t_index[dte["dt"].iloc[r]]
                k = n[i]
                if k < 5:
                    continue
                vx = sxx[i] - sx[i] ** 2 / k
                if vx <= 1e-9:
                    continue
                bp = (sxy[i] - sx[i] * sy[i] / k) / vx
                ap_ = (sy[i] - bp * sx[i]) / k
                sse = syy[i] - ap_ * sy[i] - bp * sxy[i]
                sp = np.sqrt(max(sse, 1e-9) / max(k - 2, 1))
                wgt = k / (k + SHRINK_K)
                A[r], B[r], S[r] = wgt * ap_ + (1 - wgt) * a0, wgt * bp + (1 - wgt) * b0, wgt * sp + (1 - wgt) * s0
        adaptive[te] = onset_prob(dte["SNSindex"], A, B, S, exit_thr, E)
    return pooled, adaptive

# ----------------------------------------------------------------- learned models
def logistic_oof(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X, y, g = d[cols].to_numpy(float), d["target"].to_numpy(), d["Participant"].to_numpy()
    oof = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(
            max_iter=2500, class_weight="balanced", C=0.1, random_state=SEED))]).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof

def boot_diff(y, g, a, b, rng):
    people = np.unique(g)
    idx = {p: np.where(g == p)[0] for p in people}
    D = []
    for _ in range(N_BOOT):
        s = np.concatenate([idx[p] for p in rng.choice(people, len(people))])
        if y[s].sum() == 0:
            continue
        D.append(ap(y[s], a[s]) - ap(y[s], b[s]))
    D = np.array(D)
    return D.mean(), *np.percentile(D, [2.5, 97.5]), (D <= 0).mean()

# ----------------------------------------------------------------- main


# ==================================================================================================
# Participant-macro metrics and thresholds chosen on training participants  (formerly pi_protocol.py)
# ==================================================================================================
SNS = ["SNSindex", "sns_delta_15min", "sns_z_past", "streak"]
FULL = SNS + rc.COVARS_PAST
N_BOOT_MACRO = 2000

def data():
    w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
    w0["dt"] = pd.to_datetime(w0["dt"])
    w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
    w = rc.rebuild(w0, None)
    return w, rc.decision_points(w)

def choose_threshold(scores, y, g):
    """Maximize participant-macro balanced accuracy; ties -> closest to .5, then smaller."""
    cand = np.unique(np.r_[scores, 0.5])
    per = []
    for p in np.unique(g):
        m = g == p
        yp, sp = y[m], scores[m]
        if yp.min() == yp.max():
            continue
        pos, neg = np.sort(sp[yp == 1]), np.sort(sp[yp == 0])
        sens = 1 - np.searchsorted(pos, cand, side="left") / len(pos)       # P(score >= t | pos)
        spec = np.searchsorted(neg, cand, side="left") / len(neg)           # P(score <  t | neg)
        per.append((sens + spec) / 2)
    if not per:
        return 0.5
    ba = np.mean(per, axis=0)
    best = ba.max()
    ties = cand[np.isclose(ba, best)]
    d = np.abs(ties - 0.5)
    ties = ties[np.isclose(d, d.min())]
    return float(ties.min())

# ----------------------------------------------------------------- metrics
def per_participant(y, s, thr, g, prob=True):
    rows = {}
    for p in np.unique(g):
        m = g == p
        yp, sp, tp = y[m], s[m], thr[m]
        yhat = (sp >= tp).astype(int)
        r = {}
        if 0 < yp.sum() < len(yp):
            r["auc"] = roc_auc_score(yp, sp)
            r["ba"] = ((yhat[yp == 1] == 1).mean() + (yhat[yp == 0] == 0).mean()) / 2
        if yp.sum() > 0:
            r["auprc"] = average_precision_score(yp, sp)
            r["sens"] = (yhat[yp == 1] == 1).mean()
        if (yp == 0).sum() > 0:
            r["spec"] = (yhat[yp == 0] == 0).mean()
        if prob:
            r["brier"] = np.mean((sp - yp) ** 2)
        rows[p] = r
    return rows

def macro(rows, key, people=None):
    v = [rows[p][key] for p in (people if people is not None else rows) if key in rows[p]]
    return float(np.mean(v)) if v else np.nan

def summarize(rows, rng):
    out = {}
    people = np.array(list(rows))
    for key in ("auc", "auprc", "ba", "sens", "spec", "brier"):
        elig = np.array([p for p in people if key in rows[p]])
        if len(elig) == 0:
            continue
        vals = np.array([rows[p][key] for p in elig])
        boots = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(N_BOOT_MACRO)]
        out[key] = {"mean": round(float(vals.mean()), 3), "ci": [round(float(x), 3) for x in np.percentile(boots, [2.5, 97.5])],
                    "n": int(len(elig))}
    return out

def paired(rows_a, rows_b, key, rng):
    common = [p for p in rows_a if key in rows_a[p] and key in rows_b.get(p, {})]
    diff = np.array([rows_a[p][key] - rows_b[p][key] for p in common])
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT_MACRO)]
    return {"diff": round(float(diff.mean()), 3), "ci": [round(float(x), 3) for x in np.percentile(boots, [2.5, 97.5])], "n": len(common)}


# ==================================================================================================
# The SNS-Trajectory model and out-of-fold scores  (formerly clean_results.py)
# ==================================================================================================
COV = rc.COVARS_PAST
LAGS = [f"sns_lag{k}" for k in range(6)]
rng = np.random.default_rng(rc.SEED)

def logit():
    return Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(
        max_iter=2500, class_weight="balanced", C=0.1, random_state=rc.SEED))])

def oof(d, cols, factory=logit):
    X, y, g = d[cols].to_numpy(float), d["target"].to_numpy(), d["Participant"].to_numpy()
    o = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(X, y, g):
        o[te] = factory().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return o

def build(w0, horizon_windows=2, enter=2, min_streak=3, exit_thr=None):
    rc.H, rc.ENTER, rc.MIN_STREAK = horizon_windows, enter, min_streak
    w = rc.rebuild(w0, exit_thr)
    w = w.sort_values(["Participant", "dt"]).reset_index(drop=True)
    for k in range(6):
        w[f"sns_lag{k}"] = w.groupby("Participant")["SNSindex"].shift(k)
    d = rc.decision_points(w)
    return w, d

def ci(y, g, a, b):
    m, lo, hi, p = rc.boot_diff(y, g, a, b, rng)
    return {"diff": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "p": round(p, 3)}


# ==================================================================================================
# Calibrated out-of-fold probabilities and plotting helper  (formerly fig_timeline.py)
# ==================================================================================================
def calibrated_oof(d):
    X, y, g = d[SNS].to_numpy(float), d["target"].to_numpy(), d["Participant"].to_numpy()
    out = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        inner = np.zeros(len(tr))
        for a, b in GroupKFold(4).split(X[tr], y[tr], g[tr]):
            inner[b] = logit().fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(inner, y[tr])
        out[te] = iso.predict(logit().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
    return out

def segments(t, v, max_gap_min=5.5):
    """Split a series wherever consecutive points are more than one window apart."""
    t = pd.to_datetime(pd.Series(t)).reset_index(drop=True)
    v = np.asarray(v, float)
    cut = np.r_[0, np.where(t.diff().dt.total_seconds().to_numpy()[1:] > max_gap_min * 60)[0] + 1, len(t)]
    return [(t.iloc[a:b], v[a:b]) for a, b in zip(cut[:-1], cut[1:]) if b > a]


# ==================================================================================================
# 60-minute sequences ending at forecast points  (formerly timing_models.py)
# ==================================================================================================
# leaky original features (full-recording z-scores), kept only to reproduce the old numbers

# ----------------------------------------------------------------- data
def load():
    w0 = pd.read_csv(rc.OUT / "windows.csv", low_memory=False)
    w0["dt"] = pd.to_datetime(w0["dt"])
    w0 = w0.sort_values(["Participant", "dt"]).reset_index(drop=True)
    w = rc.rebuild(w0, None).sort_values(["Participant", "dt"]).reset_index(drop=True)
    assert (w["state"].to_numpy() == w["sns_stress"].to_numpy()).all()
    return w

def sequences(w, feats):
    """12-window blocks ending at the same decision points as pi_aligned.make_sequences."""
    chk = ["SNSindex", "sns_delta_15min", "sns_z_person"] + rc.COVARS
    X, y, g = [], [], []
    for pid, d in w.groupby("Participant", sort=False):
        F = d[feats].to_numpy(float)
        ok = pd.Series(np.isfinite(d[chk].to_numpy(float)).all(axis=1).astype(int)).rolling(12).sum().to_numpy() == 12
        m = ok & (d["state"].to_numpy() == 0) & (d["streak"].to_numpy() >= 3) & np.isfinite(d["target"].to_numpy())
        for e in np.where(m)[0]:
            X.append(F[e - 11:e + 1]); y.append(int(d["target"].iloc[e])); g.append(pid)
    return np.stack(X), np.array(y), np.array(g)

# ----------------------------------------------------------------- evaluation helpers

# ----------------------------------------------------------------- main
