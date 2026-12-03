"""Storm-triggered forecast origins (work order 2026-12-03, inbox/20261204; Gate A).

An issue time t is a 3-hour bin boundary: the inputs are the bins that end at or before t, the target the H bins
that start at t. The trigger is the ap of the last completed bin, [t − 3 h, t). Series here are indexed by bin
start, so a value indexed by an issue time is the first target bin and `shift(1)` is the trigger bin.
"""
import numpy as np
import pandas as pd

THRESHOLD = 48.0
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
