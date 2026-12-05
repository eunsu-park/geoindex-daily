"""Storm-triggered forecast origins (work order 2026-12-03, inbox/20261204; Gate A).

An issue time t is a 3-hour bin boundary: the inputs are the bins that end at or before t, the target the H bins
that start at t. The trigger is the ap of the last completed bin, [t − 3 h, t). Series here are indexed by bin
start, so a value indexed by an issue time is the first target bin and `shift(1)` is the trigger bin.
"""
import numpy as np
import pandas as pd

THRESHOLD = 48.0
AP_MAX = 400.0                                           # the largest value the 3-hour ap index takes; point forecasts are capped here
BIN = pd.Timedelta(hours=3)
SLOTS_PER_BIN = 36                                       # 5-minute slots in a 3-hour bin
# name → (df_omni_1min column, unit, frame); the seven variables of the work order (SW-D); SW-C leaves out bx_gse
SW_VARS = {"vsw": ("bulk_speed", "km/s", ""), "np": ("proton_density", "cm^-3", ""), "tp": ("ion_temperature", "K", ""),
           "bx_gse": ("bx_gse", "nT", "GSE"), "by_gsm": ("by_gsm", "nT", "GSM"), "bz_gsm": ("bz_gsm", "nT", "GSM"),
           "f": ("bt", "nT", "scalar magnitude (OMNI F)")}
SW_C = ["vsw", "np", "tp", "by_gsm", "bz_gsm", "f"]


def trigger_ap(ap: pd.Series) -> pd.Series:
    """ap of the last completed bin before each issue time (index = issue time = start of the first target bin)."""
    return ap.shift(1)


def eligible(f3: pd.DataFrame, cols: list[str], L_bins: int, H: int) -> pd.Series:
    """True at issue times whose L_bins input bins (all `cols`) and H target bins of ap are complete."""
    ok_in = f3[cols].notna().all(axis=1).astype(int)
    hist = ok_in.rolling(L_bins, min_periods=L_bins).sum().shift(1) == L_bins          # bins [t − L, t)
    ok_y = f3["ap"].notna().astype(int)
    tgt = ok_y[::-1].rolling(H, min_periods=H).sum()[::-1] == H                        # bins [t, t + H)
    return hist & tgt


def episodes(ap: pd.Series, gap_hours: int = 24, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Storm episodes: bins with ap ≥ threshold; two such bins less than `gap_hours` apart are one episode.

    Returns one row per episode (start = first storm bin start, end = last storm bin end, peak ap and its first bin,
    number of storm bins) and, as attrs["bin_episode"], the episode id of every storm bin (index = bin start).
    """
    storm = ap.index[(ap >= threshold).to_numpy()]
    new = np.r_[True, (storm[1:] - (storm[:-1] + BIN)) >= pd.Timedelta(hours=gap_hours)]
    eid = pd.Series(np.cumsum(new) - 1, index=storm)
    rows = []
    for e, idx in eid.groupby(eid).groups.items():
        v = ap.loc[idx]
        rows.append({"episode": e, "start": idx[0], "end": idx[-1] + BIN, "peak_ap": v.max(), "peak_time": v.idxmax(),
                     "n_storm_bins": len(idx)})
    out = pd.DataFrame(rows)
    out.attrs["bin_episode"] = eid
    return out


def load_omni_3h(conn, start: str, end: str) -> pd.DataFrame:
    """OMNI 1-minute (bow-shock-shifted, fills already NULL) → 3-hour bins through 5-minute means.

    Index = bin start (UTC, naive); columns <name> (mean of the 5-minute means) and n_<name> (5-minute slots with a
    valid value, of SLOTS_PER_BIN) for the names of SW_VARS. Coverage is counted in 5-minute slots because the
    plasma instrument samples slower than once a minute, so valid 1-minute plasma values never fill a bin. A bin
    with no row has count 0 and NaN mean. F is the mean scalar magnitude, not the magnitude of the mean vector.
    """
    o = "timestamptz '2000-01-01 00:00+00'"
    inner = ", ".join(f"avg({c}) as {n}" for n, (c, _, _) in SW_VARS.items())
    outer = ", ".join(f"avg({n}) as {n}, count({n}) as n_{n}" for n in SW_VARS)
    sql = (f"select date_bin('3 hours', t5, {o}) at time zone 'UTC' as time, {outer} from "
           f"(select date_bin('5 minutes', datetime, {o}) as t5, {inner} from df_omni_1min "
           "where datetime >= %s and datetime < %s group by 1) s group by 1 order by 1")
    cur = conn.cursor()
    cur.execute(sql, (f"{start}+00", f"{end}+00"))
    df = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description]).set_index("time")
    df.index = pd.to_datetime(df.index)
    df = df.reindex(pd.date_range(start, end, freq="3h", inclusive="left", name="time")).astype(float)
    cnt = [f"n_{n}" for n in SW_VARS]
    df[cnt] = df[cnt].fillna(0)
    return df


def longest_gap(valid: np.ndarray) -> int:
    """Length of the longest run of False."""
    best = run = 0
    for v in valid:
        run = 0 if v else run + 1
        best = max(best, run)
    return best


# ---- Gate B dataset: every-3-hour issue times with causal inputs --------------------------------------------------

L1_SPACECRAFT = ("ACE", "DSCOVR", "WIND", "SOHO")
# Storm-blocked cross-validation inside split A's training and validation years: whole calendar years per fold,
# assigned so each fold holds 37–40 of the 192 triggered storm episodes and at least one with a peak ap ≥ 132
# (counts of 2026-12-04, every-3-hour schedule; the test years 2022–2025 are in no fold).
CV_YEAR_FOLD = {2015: 0, 2012: 1, 2021: 1, 2016: 2, 2018: 2, 2020: 2, 2013: 3, 2017: 3, 2010: 4, 2011: 4, 2014: 4, 2019: 4}
CV_FOLDS = 5


def sw_inputs(sw: pd.DataFrame, min_coverage: float = 0.6) -> pd.DataFrame:
    """Solar wind model inputs per 3-hour bin: <name> (NaN below the coverage rule), cov_<name> and m_<name> (1 valid).

    `sw` is the table of `load_omni_3h`. A value is kept when at least `min_coverage` of the bin's 5-minute slots
    are valid; nothing is filled here (the imputation value is fitted on the training origins at training time).
    """
    out = {}
    for n in SW_VARS:
        cov = sw[f"n_{n}"] / SLOTS_PER_BIN
        ok = cov >= min_coverage
        out[n], out[f"cov_{n}"], out[f"m_{n}"] = sw[n].where(ok), cov, ok.astype(np.int8)
    return pd.DataFrame(out, index=sw.index)


def image_slot_times(t, n: int, step_hours: int) -> pd.DatetimeIndex:
    """The `n` image slots (every `step_hours` from 00 UT) strictly before issue time t, oldest first.

    A slot's frame is taken within ± step_hours / 2 of the slot time, so a slot before t on the 3-hour issue grid
    has its frame at or before t. At a 00 UT issue these are the slots of the n · step_hours / 24 UT days before,
    i.e. the window of the daily schedule.
    """
    last = (pd.Timestamp(t) - pd.Timedelta(1, "us")).floor(f"{step_hours}h")
    return pd.date_range(end=last, periods=n, freq=f"{step_hours}h")


def window_complete(ok: pd.Series, issue_times: pd.DatetimeIndex, n: int, step_hours: int) -> np.ndarray:
    """True where all `n` slots of `image_slot_times` are True in `ok` (index = slot time, regular grid)."""
    full = ok.astype(int).rolling(n, min_periods=n).sum() == n            # indexed by the window's last slot
    last = (issue_times - pd.Timedelta(1, "us")).floor(f"{step_hours}h")
    return full.reindex(last).fillna(False).to_numpy(bool)


def causal_fill(own: pd.Series, max_hours: int = 24) -> pd.DataFrame:
    """Fill rule for slots without a frame that never looks ahead: the nearest earlier slot within `max_hours`.

    `own` (index = slot time, regular grid) is True where the slot has its own frame. Returns per slot `fill`
    (own / earlier / neutral), `source_slot` (NaT for neutral) and `offset_h` (≤ 0). The daily schedule's rule
    (scripts/fill_lasco12.py) takes the nearest slot on either side, which can lie after an issue time.
    """
    t = own.index.to_series()
    src = t.where(own.to_numpy()).ffill()
    off = (src - t).dt.total_seconds() / 3600
    src = src.where(off >= -max_hours)
    fill = np.where(own.to_numpy(), "own", np.where(src.notna().to_numpy(), "earlier", "neutral"))
    return pd.DataFrame({"slot_time": own.index, "fill": fill, "source_slot": src.to_numpy(),
                         "offset_h": off.where(src.notna()).to_numpy()})


def cv_fold(issue_times: pd.DatetimeIndex, year_fold: dict = CV_YEAR_FOLD) -> np.ndarray:
    """Cross-validation fold of each issue time, by the calendar year of its last input bin; −1 for other years."""
    return (issue_times - BIN).year.map(lambda y: year_fold.get(y, -1)).to_numpy()


def cv_train_mask(issue_times: pd.DatetimeIndex, fold: np.ndarray, k: int, purge_hours: int = 168) -> np.ndarray:
    """Training origins for validation fold k: the other folds, minus origins within `purge_hours` of a fold-k origin.

    168 h = the 4-day lookback plus the 72-h horizon, so no training window (inputs or target) overlaps a
    validation window at any horizon and a storm at a year boundary is never on both sides.
    """
    val = issue_times[fold == k]
    pos = np.searchsorted(val, issue_times)
    gap = pd.Timedelta(hours=purge_hours)
    near = np.zeros(len(issue_times), bool)
    for side in (pos - 1, pos):
        ok = (side >= 0) & (side < len(val))
        near[ok] |= np.abs(issue_times[ok] - val[side[ok]]) < gap
    return (fold >= 0) & (fold != k) & ~near


def load_donki_drivers(conn) -> tuple[pd.Series, pd.Series]:
    """DONKI event times for after-the-fact driver labels (swpy_data): CME-linked shocks at Earth, HSS seen at L1."""
    cur = conn.cursor()
    cur.execute("select distinct i.event_time at time zone 'UTC' from donki_ips i join donki_link l "
                "on l.activity_id = i.activity_id where i.location = 'Earth' and l.linked_id like '%%-CME-%%' order by 1")
    shocks = pd.Series(pd.to_datetime([r[0] for r in cur.fetchall()]))
    cur.execute("select event_time at time zone 'UTC', instruments from donki_hss order by 1")
    rows = [r for r in cur.fetchall() if any(s in (r[1] or "").upper() for s in L1_SPACECRAFT)]
    return shocks, pd.Series(pd.to_datetime([r[0] for r in rows]))


def episode_drivers(ep: pd.DataFrame, shocks: pd.Series, hss: pd.Series, before_hours: int = 48) -> list[str]:
    """CME: a CME-linked shock at Earth in [start − before_hours, end]; HSS: a high-speed stream there; else unknown."""
    out = []
    for s, e in zip(ep.start, ep.end):
        lo = s - pd.Timedelta(hours=before_hours)
        c, h = ((shocks >= lo) & (shocks <= e)).any(), ((hss >= lo) & (hss <= e)).any()
        out.append("mixed" if c and h else "CME" if c else "HSS" if h else "unknown")
    return out
