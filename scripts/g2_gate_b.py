"""G2 pre-flight audit, Gate B: OMNI 1-minute source and hourly solar wind coverage (work order 2026-12-08).

Read-only, no model and no training. Reads the OMNI 1-minute table `df_omni_1min` of the data server's `swpy_data`
(read-only role, SWPY_DB_* from ~/.research_env) one year at a time into a minute extract, then audits from the
extract. Source facts (NASA OMNI HROdocum): minute time tags are the start of the minute and are arrival times at the
bow-shock nose; OMNI's flow pressure is 2e-6 Np V^2 nPa (4 % alpha assumed). The table stores HRO words 9-10, 14-19,
22-31 (swpy-backend `sources/omni.py`), not the spacecraft IDs, point counts or RMS words.

Hourly slot [s, s + 1 h) aggregates the minute tags s .. s + 59 min and is complete at s + 1 h. The eight G2 values:
mean Vsw, Np, Tp, By_GSM, Bz_GSM, Bt (OMNI word 14, mean of the field magnitude), minimum of the valid 1-minute Bz_GSM,
and the mean of the minute-paired proton-only pressure 1.6726e-6 Np Vsw^2. Validity is counted two ways and nothing
is chosen here: valid minutes of 60, and 5-minute slots with a valid minute of 12 (the W49 3-hour rule's unit).

Writes to $GEOINDEX_DAILY_DATA/storm3h/g2_data_preflight_20261208/ (gate_b_* files, 01 / 03 / 05b / 06 OMNI parts)
and the minute extract to ~/Projects/GeoIndex/datasets/cache/ (rebuildable; reused when present unless --refresh).

    source ~/.research_env && python scripts/g2_gate_b.py
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.db import connect  # noqa: E402
from geoindex_daily.storm import load_omni_3h  # noqa: E402

START, END = pd.Timestamp("2010-01-01"), pd.Timestamp("2026-01-01")      # inputs end before the last issue, 2026-01-01
# channel -> (df_omni_1min column, HRO word, unit, frame, fill sentinel in the source file)
COLS = {"vsw": ("bulk_speed", 22, "km/s", "scalar flow speed", "99999.9"),
        "np": ("proton_density", 26, "cm^-3", "", "999.99"),
        "tp": ("ion_temperature", 27, "K", "", "9999999."),
        "by": ("by_gsm", 18, "nT", "GSM", "9999.99"),
        "bz": ("bz_gsm", 19, "nT", "GSM", "9999.99"),
        "bt": ("bt", 14, "nT", "field magnitude average (not |<B>|)", "9999.99"),
        "bx": ("bx_gse", 15, "nT", "GSE = GSM", "9999.99"),
        "fp": ("flow_pressure", 28, "nPa", "OMNI 2e-6 Np V^2", "99.99")}
PDYN_K = 1.6726e-6
G2 = ["vsw", "np", "tp", "by", "bz", "bt", "bz_min", "pdyn"]
G1_3H = {"vsw": "vsw", "np": "np", "tp": "tp", "by": "by_gsm", "bz": "bz_gsm", "bt": "f"}
RULES = {"min50": ("n", 30), "min60": ("n", 36), "min80": ("n", 48), "slot50": ("s", 6), "slot60": ("s", 8),
         "slot80": ("s", 10)}
SPLITS = {"train": ("2010-01-01", "2020-01-01"), "val": ("2020-01-01", "2022-01-01"), "test": ("2022-01-01", "2026-01-01")}
SHOCK_EVENTS = ("ST01", "ST02")


def extract(path: Path) -> dict:
    """Minute extract [START, END) on a regular grid, one query per year; returns the snapshot record."""
    cols = ["percent_interp", "timeshift_sec"] + [c[0] for c in COLS.values()]
    parts, per_year = [], {}
    with connect("swpy_data", timeout=30) as conn:
        cur = conn.cursor()
        for y in range(START.year, END.year):
            cur.execute(f"select datetime at time zone 'UTC', {', '.join(cols)} from df_omni_1min "
                        "where datetime >= %s and datetime < %s order by 1", (f"{y}-01-01 00:00+00", f"{y + 1}-01-01 00:00+00"))
            rows = cur.fetchall()
            d = pd.DataFrame.from_records(rows, columns=["time"] + cols)
            del rows
            d["time"] = pd.to_datetime(d.time)
            d[cols] = d[cols].astype("float32")
            per_year[y] = {"rows": len(d), "duplicate_times": int(d.time.duplicated().sum())}
            parts.append(d)
            print(f"  {y}: {len(d)} rows", flush=True)
        cur.execute("select max(datetime) at time zone 'UTC' from df_omni_1min")
        latest = str(cur.fetchone()[0])
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(path, index=False)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    snap = {"extracted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "table": "swpy_data.df_omni_1min",
            "range": [str(START), str(END)], "table_latest_minute": latest, "per_year": per_year, "sha256": h}
    path.with_suffix(".json").write_text(json.dumps(snap, indent=1))
    return snap


def runs_false(v: np.ndarray) -> np.ndarray:
    """Longest run of False along axis 1."""
    best = np.zeros(len(v), int)
    run = np.zeros(len(v), int)
    for j in range(v.shape[1]):
        run = np.where(v[:, j], 0, run + 1)
        best = np.maximum(best, run)
    return best


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="re-extract the minutes from the database")
    args = p.parse_args()
    data = default_data_dir()
    out = data / "storm3h" / "g2_data_preflight_20261208"
    cache = Path.home() / "Projects" / "GeoIndex" / "datasets" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    xpath = cache / f"omni_1min_{START:%Y%m%d}_{END:%Y%m%d}.parquet"
    if args.refresh or not xpath.exists():
        print("extracting minutes", flush=True)
        snap = extract(xpath)
    else:
        snap = json.loads(xpath.with_suffix(".json").read_text())
    print(f"extract {xpath.name}: {snap['extracted_utc']}, sha256 {snap['sha256'][:12]}", flush=True)

    # ---- regular minute grid ---------------------------------------------------------------------
    raw = pd.read_parquet(xpath)
    grid = pd.date_range(START, END, freq="min", inclusive="left")
    m = raw.set_index("time").reindex(grid)
    has_row = grid.isin(raw.time)
    del raw
    nh = len(grid) // 60
    hours = grid[::60]
    A = {k: m[c].to_numpy("float64").reshape(nh, 60) for k, (c, *_) in COLS.items()}
    year_h = hours.year.to_numpy()

    # ---- 01 source inventory (OMNI rows) ---------------------------------------------------------
    inv = []
    for k, (c, word, unit, frame, fill) in COLS.items():
        v = ~np.isnan(A[k].ravel())
        inv.append({"stream": "OMNI 1-min", "channel": k, "db_column": c, "hro_word": word, "unit": unit, "frame": frame,
                    "source_fill_sentinel": fill, "minutes_in_range": len(grid), "rows_present": int(has_row.sum()),
                    "valid_minutes": int(v.sum()), "first_valid": grid[v.argmax()], "last_valid": grid[len(v) - 1 - v[::-1].argmax()],
                    "source": "NASA SPDF omni_min<YYYY>.asc (HRO 1-min, bow-shock-nose shifted, definitive), ingested by "
                              "swpy-backend sources/omni.py; fills -> NULL; yearly files revised in place, no version stored",
                    "not_stored": "IMF / plasma spacecraft ID (words 5-6), points in averages (7-8), RMS (11-13, 20-21)",
                    "extract": f"{xpath.name} {snap['extracted_utc']} sha256 {snap['sha256'][:16]}"})
    pd.DataFrame(inv).to_csv(out / "01_source_inventory_omni.csv", index=False)

    # ---- hourly aggregation ----------------------------------------------------------------------
    pair = ~np.isnan(A["np"]) & ~np.isnan(A["vsw"])
    pd_min = np.where(pair, PDYN_K * A["np"] * A["vsw"] ** 2, np.nan)
    hv = {}
    with np.errstate(all="ignore"):
        for k in ("vsw", "np", "tp", "by", "bz", "bt"):
            hv[k] = np.nanmean(A[k], 1)
        hv["pdyn"] = np.nanmean(pd_min, 1)
        srt = np.sort(A["bz"], 1)                                         # NaN last
        hv["bz_min"], hv["bz_min2"] = srt[:, 0], srt[:, 1]
        hv["bz_p05"] = np.nanpercentile(A["bz"], 5, axis=1)
        hv["fp_omni"] = np.nanmean(A["fp"], 1)
    cnt = {k: (~np.isnan(A[k])).sum(1) for k in ("vsw", "np", "tp", "by", "bz", "bt")}
    cnt["bz_min"], cnt["pdyn"] = cnt["bz"], pair.sum(1)
    slot = {k: (~np.isnan(A[k])).reshape(nh, 12, 5).any(2).sum(1) for k in ("vsw", "np", "tp", "by", "bz", "bt")}
    slot["bz_min"], slot["pdyn"] = slot["bz"], pair.reshape(nh, 12, 5).any(2).sum(1)
    hourly = pd.DataFrame({**{k: hv[k] for k in G2 + ["bz_min2", "bz_p05", "fp_omni"]},
                           **{f"n_{k}": cnt[k] for k in G2}, **{f"s_{k}": slot[k] for k in G2}}, index=hours)
    hourly.index.name = "slot_start"
    hourly.to_parquet(out / "gate_b_hourly_audit.parquet")
    valid = {r: {k: (cnt[k] if u == "n" else slot[k]) >= thr for k in G2} for r, (u, thr) in RULES.items()}

    # ---- cohort windows --------------------------------------------------------------------------
    c = pd.read_parquet(data / "storm_trigger" / "storm3h_issue_times.parquet")
    c = c[c.use_24].reset_index(drop=True)
    t = pd.DatetimeIndex(c.issue_time)
    pos = ((t - START) // pd.Timedelta(hours=1)).to_numpy()              # slot index of t (t itself may equal END)
    assert (pos >= 96).all(), "issue window before the extract"
    win = pos[:, None] + np.arange(-96, 0)[None]
    in_win = {s: np.zeros(nh, bool) for s in SPLITS}
    for s in SPLITS:
        w = win[(c.split == s).to_numpy()].ravel()
        in_win[s][w] = True

    # ---- 03 coverage by year and split ----------------------------------------------------------
    rows = []
    groups = [(f"year {y}", "train" if y < 2020 else "val" if y < 2022 else "test", year_h == y)
              for y in range(START.year, END.year)]
    groups += [(f"split {s} (hours in cohort issue windows)", s, in_win[s]) for s in SPLITS]
    groups += [(f"split {s} triggered issue windows", s, np.isin(np.arange(nh), win[((c.split == s) & c.triggered).to_numpy()].ravel()))
               for s in SPLITS]
    for name, s, msk in groups:
        for k in G2:
            src = "pdyn pair" if k == "pdyn" else "bz" if k == "bz_min" else k
            mins = (pair if k == "pdyn" else ~np.isnan(A[src if k != "bz_min" else "bz"]))[msk]
            rows.append({"group": name, "split": s, "channel": k, "hours": int(msk.sum()),
                         "valid_minute_frac": round(float(mins.mean()), 4),
                         "median_valid_minutes_per_hour": float(np.median(cnt[k][msk])),
                         "hours_with_no_valid_minute_frac": round(float((cnt[k][msk] == 0).mean()), 4),
                         **{f"hours_valid_{r}": round(float(valid[r][k][msk].mean()), 4) for r in RULES}})
    cov = pd.DataFrame(rows)
    cov.to_csv(out / "03_omni_coverage_by_year_and_split.csv", index=False)

    # ---- 05b per-issue hourly window coverage -----------------------------------------------------
    per = pd.DataFrame({"issue_id": t.strftime("%Y-%m-%dT%H:%MZ"), "split": c.split, "triggered": c.triggered,
                        "episode_id": c.episode.astype("Int64")})
    for r in ("min60", "slot60"):
        allv = np.ones(nh, bool)
        for k in G2:
            per[f"g2_{r}_frac_{k}"] = valid[r][k][win].mean(1).round(4)
            per[f"g2_{r}_last_hour_ok_{k}"] = valid[r][k][pos - 1]
            allv &= valid[r][k]
        per[f"g2_{r}_frac_all8"] = allv[win].mean(1).round(4)
        per[f"g2_{r}_longest_gap_all8_h"] = runs_false(allv[win])
    per.to_csv(out / "05b_issue_hourly_sw_coverage.csv", index=False)

    # ---- QC: pressure, impossible values, repeated plasma minutes, Bz minimum ------------------------
    with np.errstate(all="ignore"):
        trip = pair & ~np.isnan(A["fp"])
        k_native = np.nanmedian((A["fp"] / (A["np"] * A["vsw"] ** 2))[trip])
        native_est = 2e-6 * A["np"] * A["vsw"] ** 2
        bmag = np.sqrt(A["bx"] ** 2 + A["by"] ** 2 + A["bz"] ** 2)
        rep = np.zeros_like(pair)
        rep[:, 1:] = pair[:, 1:] & pair[:, :-1] & (A["vsw"][:, 1:] == A["vsw"][:, :-1]) & (A["np"][:, 1:] == A["np"][:, :-1]) \
            & (A["tp"][:, 1:] == A["tp"][:, :-1])
        bvalid = ~np.isnan(A["bz"]) & ~np.isnan(A["by"]) & ~np.isnan(A["bt"])
        brep = np.zeros_like(bvalid)
        brep[:, 1:] = bvalid[:, 1:] & bvalid[:, :-1] & (A["bz"][:, 1:] == A["bz"][:, :-1]) & (A["by"][:, 1:] == A["by"][:, :-1]) \
            & (A["bt"][:, 1:] == A["bt"][:, :-1])
        # Bz spike: deviation from the median of up to 3 valid minutes on each side, inside the same hour (causal for
        # an hourly aggregate that becomes available at the end of the hour)
        bz = A["bz"]
        nb = np.stack([np.pad(bz, ((0, 0), (s, 0)), constant_values=np.nan)[:, :60] if s > 0 else
                       np.pad(bz, ((0, 0), (0, -s)), constant_values=np.nan)[:, -s:] for s in (1, 2, 3, -1, -2, -3)])
        dev = bz - np.nanmedian(nb, 0)
    train_years = (year_h < 2020)
    d_tr = np.abs(dev[train_years])
    d_tr = d_tr[~np.isnan(d_tr)]
    q = {p_: float(np.quantile(d_tr, p_)) for p_ in (0.99, 0.999, 0.9999, 0.99999)}
    T = float(np.ceil(max(10.0, q[0.9999])))                              # fixed on 2010-2019 minutes only
    imin = np.where(np.isnan(bz).all(1), 0, np.nanargmin(np.where(np.isnan(bz), np.inf, bz), 1))
    dev_at_min = dev[np.arange(nh), imin]
    spike_hour = (dev_at_min < -T) & (cnt["bz"] > 0)
    qc = []
    for y in range(START.year, END.year):
        yy = year_h == y
        qc.append({"year": y, "split": "train" if y < 2020 else "val" if y < 2022 else "test",
                   "minutes_np_le0": int((A["np"][yy] <= 0).sum()), "minutes_vsw_le0": int((A["vsw"][yy] <= 0).sum()),
                   "minutes_tp_le0": int((A["tp"][yy] <= 0).sum()),
                   "minutes_bvec_gt_bt_by_0.05": int((bmag[yy] > A["bt"][yy] + 0.05).sum()),
                   "minutes_pair_valid": int(pair[yy].sum()),
                   "minutes_pair_valid_omni_fp_null": int((pair[yy] & np.isnan(A["fp"][yy])).sum()),
                   "minutes_omni_convention_ge_99.99": int((native_est[yy] >= 99.99).sum()),
                   "pdyn_minute_p50": float(np.nanmedian(pd_min[yy])), "pdyn_minute_p999": float(np.nanquantile(pd_min[yy], 0.999)),
                   "pdyn_minute_max": float(np.nanmax(pd_min[yy])),
                   "plasma_minutes_repeating_previous_frac": round(float(rep[yy].sum() / max(pair[yy].sum(), 1)), 4),
                   "imf_minutes_repeating_previous_frac": round(float(brep[yy].sum() / max(bvalid[yy].sum(), 1)), 4),
                   "hours_bz_min_spike": int(spike_hour[yy].sum()),
                   "hours_bz_min_minus_second_gt_5nT": int(((hv["bz_min2"] - hv["bz_min"])[yy] > 5).sum()),
                   "hours_with_bz": int((cnt["bz"][yy] > 0).sum())})
    qc = pd.DataFrame(qc)
    qc.to_csv(out / "gate_b_qc_by_year.csv", index=False)

    # ---- drift: frozen 3-hour table against the database now ---------------------------------------
    f3 = pd.read_parquet(data / "features_sw_3h.parquet")
    with connect("swpy_data", timeout=30) as conn:
        now = load_omni_3h(conn, str(f3.index[0]), str(f3.index[-1] + pd.Timedelta(hours=3)))
    drift = []
    cohort_bins = set(pd.DatetimeIndex(np.unique((t.values[:, None] - np.arange(3, 97, 3).astype("timedelta64[h]")[None]).ravel())))
    for v in ("vsw", "np", "tp", "bx_gse", "by_gsm", "bz_gsm", "f"):
        a, b = f3[v], now[v].reindex(f3.index)
        na, nb_ = f3[f"n_{v}"], now[f"n_{v}"].reindex(f3.index)
        ch = ~(np.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)) | (na != nb_)
        idx = f3.index[ch.to_numpy()]
        drift.append({"variable": v, "bins": len(f3), "bins_changed": int(ch.sum()),
                      "bins_changed_in_cohort_windows": int(sum(x in cohort_bins for x in idx)),
                      "first_changed": idx.min() if len(idx) else None, "last_changed": idx.max() if len(idx) else None,
                      "max_abs_diff": float(np.nanmax(np.abs(a - b))) if len(idx) else 0.0})
    drift = pd.DataFrame(drift)
    drift.to_csv(out / "gate_b_snapshot_drift.csv", index=False)

    # ---- access vs coverage ------------------------------------------------------------------------
    acc = []
    nullrow = has_row.copy()
    for cn, *_ in COLS.values():
        nullrow &= np.isnan(m[cn].to_numpy())
    for y in range(START.year, END.year):
        yy = (grid.year == y)
        allnull = yy & nullrow
        acc.append({"year": y, "query_ok": True, "minutes": int(yy.sum()), "rows_present": int((has_row & yy).sum()),
                    "rows_all_null": int(allnull.sum()), "duplicate_times": snap["per_year"][str(y)]["duplicate_times"]
                    if str(y) in snap["per_year"] else snap["per_year"][y]["duplicate_times"]})
    pd.DataFrame(acc).to_csv(out / "gate_b_access_by_year.csv", index=False)

    # ---- ST01-ST10 and the 2024 shock windows ------------------------------------------------------
    sel = pd.read_csv(data / "storm3h" / "event_profiles_w49" / "01_selected_events.csv", parse_dates=["t0", "shock_utc"])
    st_rows = []
    for e in sel.itertuples():
        i = hours.get_loc(e.t0)
        row = {"st_id": e.st_id, "episode_id": e.episode, "t0": e.t0, "driver": e.driver, "shock_utc": e.shock_utc,
               "last_minute_considered": e.t0 - pd.Timedelta(minutes=1)}
        for r in ("min60", "slot60"):
            allv = np.ones(96, bool)
            for k in G2:
                w = valid[r][k][i - 96:i]
                allv &= w
                row[f"{r}_frac_{k}"] = round(float(w.mean()), 4)
                last = np.flatnonzero(w)
                row[f"{r}_last_valid_slot_end_minus_t0_h_{k}"] = int(last[-1] - 96 + 1) if len(last) else None
            row[f"{r}_frac_all8"] = round(float(allv.mean()), 4)
            row[f"{r}_longest_gap_all8_h"] = int(runs_false(allv[None])[0])
        for k in ("bz", "vsw", "np", "pdyn"):
            row[f"valid_minutes_last_3h_{k}"] = int(cnt[k][i - 3:i].sum())
        row["bz_min_last_hour"], row["bz_mean_last_hour"] = hv["bz_min"][i - 1], hv["bz"][i - 1]
        row["pdyn_last_hour"], row["vsw_last_hour"] = hv["pdyn"][i - 1], hv["vsw"][i - 1]
        row["lasco_c2"] = "Gate C"
        st_rows.append(row)
    pd.DataFrame(st_rows).to_csv(out / "06_storm10_hourly_source_audit.csv", index=False)

    feat3 = pd.read_parquet(data / "storm_trigger" / "storm3h_features.parquet")
    sw_rows = []
    for e in sel[sel.st_id.isin(SHOCK_EVENTS)].itertuples():
        for hs in pd.date_range(e.t0 - pd.Timedelta(hours=24), e.t0 + pd.Timedelta(hours=24), freq="h", inclusive="left"):
            i = hours.get_loc(hs)
            b3 = hs.floor("3h")
            r = {"st_id": e.st_id, "t0": e.t0, "shock_utc": e.shock_utc, "slot_start": hs, "slot_end": hs + pd.Timedelta(hours=1),
                 "usable_at_t0": hs + pd.Timedelta(hours=1) <= e.t0}
            for k in G2:
                r[f"h1_{k}"] = round(float(hv[k][i]), 3) if not np.isnan(hv[k][i]) else None
                r[f"n_{k}"] = int(cnt[k][i])
            r["h1_bz_min2"], r["h1_bz_p05"], r["h1_fp_omni"] = hv["bz_min2"][i], hv["bz_p05"][i], hv["fp_omni"][i]
            r["bz_min_spike_flag"] = bool(spike_hour[i])
            r["g1_bin_start"] = b3
            for k, v in G1_3H.items():
                r[f"g1_3h_{k}"] = feat3.at[b3, v]
            sw_rows.append(r)
    sw = pd.DataFrame(sw_rows)
    sw.to_csv(out / "gate_b_shock_windows_2024.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex="col")
    for j, e in enumerate(sel[sel.st_id.isin(SHOCK_EVENTS)].itertuples()):
        lo, hi = e.t0 - pd.Timedelta(hours=24), e.t0 + pd.Timedelta(hours=24)
        i0, i1 = grid.get_loc(lo), grid.get_loc(hi)
        g, s_ = grid[i0:i1], sw[sw.st_id == e.st_id]
        mb = A["bz"].ravel()[i0:i1]
        ax[0, j].plot(g, mb, lw=0.5, c="0.6", label="1-min Bz GSM")
        ax[0, j].step(s_.slot_start, s_.h1_bz, where="post", c="C0", label="hourly mean")
        ax[0, j].step(s_.slot_start, s_.h1_bz_min, where="post", c="C3", label="hourly min")
        ax[0, j].step(s_.slot_start, s_.g1_3h_bz, where="post", c="k", ls="--", label="G1 3-h mean")
        ax[1, j].plot(g, pd_min.ravel()[i0:i1], lw=0.5, c="0.6", label="1-min Pdyn (proton)")
        ax[1, j].step(s_.slot_start, s_.h1_pdyn, where="post", c="C2", label="hourly mean Pdyn")
        ax[2, j].plot(g, A["vsw"].ravel()[i0:i1], lw=0.5, c="0.6", label="1-min Vsw")
        ax[2, j].step(s_.slot_start, s_.h1_vsw, where="post", c="C1", label="hourly mean")
        ax[2, j].step(s_.slot_start, s_.g1_3h_vsw, where="post", c="k", ls="--", label="G1 3-h mean")
        for a_ in ax[:, j]:
            a_.axvline(e.t0, c="r", lw=1)
            a_.axvline(e.shock_utc, c="m", lw=1, ls=":")
        ax[0, j].set_title(f"{e.st_id}: issue t0 {e.t0:%Y-%m-%d %H} UT (red), shock {e.shock_utc:%H:%M} (magenta)")
        ax[0, j].set_ylabel("Bz GSM, nT"); ax[1, j].set_ylabel("Pdyn, nPa"); ax[2, j].set_ylabel("Vsw, km/s")
        for a_ in ax[:, j]:
            a_.legend(fontsize=7, loc="upper left")
    fig.suptitle("OMNI 1-min source vs proposed hourly values and G1 3-hour means (source QC only; after t0 is not an input)")
    fig.autofmt_xdate()
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "gate_b_shock_windows_2024.png", dpi=130)

    summary = {"extract": snap, "pdyn_native_constant_median": float(k_native), "pdyn_k_proton": PDYN_K,
               "bz_spike_dev_quantiles_2010_2019": q, "bz_spike_threshold_nT": T}
    (out / "gate_b_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(json.dumps({k: v for k, v in summary.items() if k != "extract"}, indent=1))
    print(drift.to_string(index=False))
    print(cov[cov.group.str.startswith("split") & ~cov.group.str.contains("triggered")]
          [["group", "channel", "valid_minute_frac", "median_valid_minutes_per_hour", "hours_valid_min60", "hours_valid_slot60"]]
          .to_string(index=False))
    print(qc.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
