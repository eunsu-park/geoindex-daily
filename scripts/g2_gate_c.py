"""G2 pre-flight audit, Gate C: LASCO C2 effective one-hour cadence (work order 2026-12-08, inbox/20261208).

Read-only, metadata only: no image tensor is built. Reads the LASCO level-0.5 header table `header.lasco_lev05` of the
data server's `swpy_header` (read-only role), the G1 slot tables (`slot_table_lasco12.parquet`,
`lasco_c2_prev12.parquet`, the frames G1 actually used), the frozen cohort, and a small sample of FITS files from the
archive (`RESEARCH_ARCHIVE_ROOT`) to check readability and geometry.

G1 product (geoindex_daily/slots.py, frames.py): C2, Orange filter, 1024 x 1024 level-0.5 frames; the slot frame is the
catalog frame nearest the even slot hour (within 60 min) that has a predecessor 6-30 min earlier; running difference =
counts/s of the frame minus counts/s of the predecessor, clipped at +-scale (calibration.json) to uint8.

Proposed G2 hourly rule simulated here (past-only): slot [s, s + 1 h) takes the latest frame with T_OBS in the slot
that has a predecessor 6-30 min earlier; the slot is complete at s + 1 h <= t. A slot without one is "missing"; its
carry-forward age is s + 1 h minus the time of the latest earlier selected frame. Two catalogs are simulated: the G1
product as is, and the same with header QC (polarizer Clear, LP program Normal or Seq PW, full field, at most 10 % zero pixels, unique T_OBS).

    source ~/.research_env && python scripts/g2_gate_c.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.db import connect  # noqa: E402

START, END = pd.Timestamp("2010-05-01"), pd.Timestamp("2026-01-01")
LO, HI = pd.Timedelta(minutes=6), pd.Timedelta(minutes=30)
H = pd.Timedelta(hours=1)
FULL = (20, 1043, 1, 1024)
PARTIAL_ZEROS = 0.1 * 1024 * 1024                            # a frame with more zero pixels than this is partial                                   # r1col, r2col, r1row, r2row of a full C2 frame
SPLITS = ("train", "val", "test")


def load_catalog() -> pd.DataFrame:
    q = ("select t_obs at time zone 'UTC' as t, filter, polar, lp_num, exptime, naxis1, naxis2, r1col, r2col, r1row, "
         "r2row, datazer, datasat, filename, file_path, file_size, version, readport from header.lasco_lev05 "
         "where detector = 'C2' and t_obs >= %s and t_obs < %s order by 1")
    with connect("swpy_header", timeout=30) as conn:
        cur = conn.cursor()
        cur.execute(q, (f"{START - pd.Timedelta(days=1)}+00", f"{END}+00"))
        d = pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
    d["t"] = pd.to_datetime(d.t)
    return d


def with_prev(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For sorted times: index of the latest earlier frame at least LO before, and whether it is within HI."""
    j = np.searchsorted(t, t - LO.to_timedelta64(), side="right") - 1
    ok = (j >= 0) & (t[np.clip(j, 0, None)] >= t - HI.to_timedelta64())
    return j, ok


def hourly(t: np.ndarray, hours: pd.DatetimeIndex, need_prev: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per hourly slot: index of the selected frame (latest in [s, s + 1 h), with a 6-30 min predecessor if need_prev)
    or -1, and the index of the latest selected-eligible frame before the slot end (for carry-forward)."""
    _, ok = with_prev(t)
    elig = np.flatnonzero(ok) if need_prev else np.arange(len(t))
    te = t[elig]
    end = (hours + H).to_numpy()
    k = np.searchsorted(te, end, side="left") - 1                       # latest eligible frame before s + 1 h
    last = np.where(k >= 0, elig[np.clip(k, 0, None)], -1)
    own = (k >= 0) & (te[np.clip(k, 0, None)] >= hours.to_numpy())
    return np.where(own, last, -1), last


def longest_run(v: np.ndarray) -> np.ndarray:
    best = np.zeros(len(v), int)
    run = np.zeros(len(v), int)
    for j in range(v.shape[1]):
        run = np.where(v[:, j], 0, run + 1)
        best = np.maximum(best, run)
    return best


def main() -> int:
    data = default_data_dir()
    out = data / "storm3h" / "g2_data_preflight_20261208"
    root = Path(os.environ["RESEARCH_ARCHIVE_ROOT"])
    cat = load_catalog()
    print(f"C2 catalog rows {len(cat)}", flush=True)

    # ---- product classes and header QC ------------------------------------------------------------------
    cat["g1_product"] = (cat["filter"] == "Orange") & (cat.naxis1 == 1024) & (cat.naxis2 == 1024)
    cat["polar_clear"] = cat.polar == "Clear"
    cat["lp_normal"] = cat.lp_num.isin(["Normal", "Seq PW"])          # Seq PW: a sequence of ordinary Clear frames
    cat["full_field"] = (cat.r1col == FULL[0]) & (cat.r2col == FULL[1]) & (cat.r1row == FULL[2]) & (cat.r2row == FULL[3])
    cat["no_zero_blocks"] = cat.datazer.fillna(0) <= PARTIAL_ZEROS     # 61 zero blocks (62,464 px) are common; see note
    cat["dup_time"] = cat.t.duplicated(keep=False)
    cat["dup_filename"] = cat.filename.duplicated(keep=False)
    cat["qc_clean"] = cat.g1_product & cat.polar_clear & cat.lp_normal & cat.full_field & cat.no_zero_blocks & ~cat.dup_time
    cat["year"] = cat.t.dt.year
    win = (cat.t >= START) & (cat.t < END)

    g1p = cat[cat.g1_product].reset_index(drop=True)
    qcc = cat[cat.qc_clean].reset_index(drop=True)
    inv = [{"stream": "LASCO C2 level 0.5", "selection": name, "frames": int(((d.t >= START) & (d.t < END)).sum()),
            "first": d.t.min(), "last": d.t.max(), "source": "swpy_header.header.lasco_lev05 (FITS headers of the archive "
            "files; T_OBS = exposure start, EXPTIME ~25 s); files under RESEARCH_ARCHIVE_ROOT/solar_images/soho/lasco/c2"}
           for name, d in (("all C2", cat), ("G1 product: Orange 1024^2", g1p), ("G1 product + header QC", qcc))]
    pd.DataFrame(inv).to_csv(out / "01_source_inventory_lasco.csv", index=False)

    # ---- frames G1 used: their header classes -------------------------------------------------------------
    st = pd.read_parquet(data / "slot_table_lasco12.parquet").dropna(subset=["file_path"])
    pv = pd.read_parquet(data / "lasco_c2_prev12.parquet").dropna(subset=["prev_path"])
    byname = cat.drop_duplicates("filename").set_index("filename")
    g1_rows = []
    for role, names in (("slot frame", st.file_path.map(lambda p: p.rsplit("/", 1)[-1])),
                        ("predecessor", pv.prev_path.map(lambda p: p.rsplit("/", 1)[-1]))):
        m = byname.reindex(names.to_numpy())
        g1_rows.append({"role": role, "frames": len(names), "found_in_header_table": int(m.t.notna().sum()),
                        **{f"not_{c}": int((m[c] == False).sum()) for c in  # noqa: E712
                           ("polar_clear", "lp_normal", "full_field", "no_zero_blocks")},
                        "dup_time": int((m.dup_time == True).sum())})  # noqa: E712
    g1q = pd.DataFrame(g1_rows)
    g1q.to_csv(out / "gate_c_g1_frames_header_qc.csv", index=False)
    g1_names = set(st.file_path.map(lambda p: p.rsplit("/", 1)[-1]))

    # ---- hourly simulation ----------------------------------------------------------------------------------
    hours = pd.date_range(START, END, freq="h", inclusive="left")
    nh = len(hours)
    sims = {}
    for name, d in (("g1product", g1p), ("qcclean", qcc)):
        t = d.t.to_numpy()
        own_i, last_i = hourly(t, hours, need_prev=True)
        own_np, last_np = hourly(t, hours, need_prev=False)
        end = (hours + H).to_numpy()
        age = np.where(last_i >= 0, (end - t[np.clip(last_i, 0, None)]) / np.timedelta64(1, "h"), np.inf)
        j, okp = with_prev(t)
        ref_gap = np.where(own_np >= 0, (t[np.clip(own_np, 0, None)] - t[np.clip(j[np.clip(own_np, 0, None)], 0, None)])
                           / np.timedelta64(1, "m"), np.nan)
        ref_gap = np.where((own_np >= 0) & (j[np.clip(own_np, 0, None)] < 0), np.inf, ref_gap)
        new_vs_g1 = (own_i >= 0) & ~np.isin(d.filename.to_numpy()[np.clip(own_i, 0, None)], list(g1_names))
        sims[name] = {"own": own_i >= 0, "age": age, "own_np": own_np >= 0, "ref_gap": ref_gap, "new_vs_g1": new_vs_g1,
                      "own_idx": own_i, "d": d}

    # ---- 04: per year ------------------------------------------------------------------------------------------
    rows = []
    yh = hours.year.to_numpy()
    for y in range(2010, 2026):
        cy = cat[win & (cat.year == y)]
        r = {"year": y, "image_product": "C2 level 0.5", "c2_exposures_all": len(cy),
             "orange_1024": int(cy.g1_product.sum()), "orange_1024_not_polar_clear": int((cy.g1_product & ~cy.polar_clear).sum()),
             "orange_1024_lp_other": int((cy.g1_product & ~cy.lp_normal).sum()),
             "orange_1024_subfield": int((cy.g1_product & ~cy.full_field).sum()),
             "orange_1024_zero_pixels_gt_10pct": int((cy.g1_product & ~cy.no_zero_blocks).sum()),
             "orange_1024_zero_pixels_any": int((cy.g1_product & (cy.datazer.fillna(0) > 0)).sum()),
             "orange_1024_lp_seq_pw": int((cy.g1_product & (cy.lp_num == "Seq PW")).sum()),
             "duplicate_t_obs": int(cy.dup_time.sum()), "duplicate_filename": int(cy.dup_filename.sum()),
             "qc_clean": int(cy.qc_clean.sum())}
        tq = qcc.t[qcc.year == y].sort_values().to_numpy()
        dt = np.diff(tq) / np.timedelta64(1, "m")
        r.update({"interval_min_median": float(np.median(dt)), "interval_min_p90": float(np.percentile(dt, 90)),
                  "interval_min_p99": float(np.percentile(dt, 99)), "gaps_ge_2h": int((dt >= 120).sum()),
                  "gaps_ge_6h": int((dt >= 360).sum()), "longest_gap_h": round(float(dt.max() / 60), 1)})
        hy = yh == y
        for name, s in sims.items():
            o, a = s["own"][hy], s["age"][hy]
            miss = ~o
            r.update({f"{name}_hourly_slots": int(hy.sum()), f"{name}_true_new_frame_rate": round(float(o.mean()), 4),
                      f"{name}_missing_rate": round(float(miss.mean()), 4),
                      f"{name}_frame_without_valid_reference_rate": round(float((s["own_np"][hy] & ~o).mean()), 4),
                      f"{name}_carry_age_h_median": float(np.median(a[miss])) if miss.any() else None,
                      f"{name}_carry_age_h_p90": float(np.percentile(a[miss], 90)) if miss.any() else None,
                      f"{name}_carry_age_h_max": float(a[miss].max()) if miss.any() else None,
                      f"{name}_longest_missing_run_h": int(longest_run(o[None])[0]),
                      f"{name}_hourly_frames_not_used_by_g1": int(s["new_vs_g1"][hy].sum())})
            g = s["ref_gap"][hy & s["own_np"]]
            r.update({f"{name}_anyframe_ref_gap_min_median": float(np.median(g[np.isfinite(g)])),
                      f"{name}_anyframe_ref_gap_min_p90": float(np.percentile(g[np.isfinite(g)], 90)),
                      f"{name}_anyframe_ref_gap_6_30min_frac": round(float(((g >= 6) & (g <= 30)).mean()), 4),
                      f"{name}_anyframe_no_earlier_frame": int((~np.isfinite(g)).sum())})
        rows.append(r)
    yr = pd.DataFrame(rows)
    yr.to_csv(out / "04_lasco_unique_frames_and_hourly_coverage.csv", index=False)

    # ---- per issue and per split ------------------------------------------------------------------------------
    c = pd.read_parquet(data / "storm_trigger" / "storm3h_issue_times.parquet")
    c = c[c.use_24].reset_index(drop=True)
    t_iss = pd.DatetimeIndex(c.issue_time)
    pos = ((t_iss - START) // H).to_numpy()
    w = pos[:, None] + np.arange(-96, 0)[None]
    per = pd.DataFrame({"issue_id": t_iss.strftime("%Y-%m-%dT%H:%MZ"), "split": c.split, "triggered": c.triggered,
                        "episode_id": c.episode.astype("Int64"),
                        "g1_lasco2h_own_of_48": c.lasco_own.astype(int)})
    for name, s in sims.items():
        o = s["own"][w]
        per[f"{name}_own_of_96"] = o.sum(1)
        per[f"{name}_longest_missing_run_h"] = longest_run(o)
        per[f"{name}_max_carry_age_h"] = np.where(o, 0, s["age"][w]).max(1).round(2)
        per[f"{name}_last_slot_own"] = o[:, -1]
        per[f"{name}_last_frame_age_h"] = s["age"][pos - 1].round(2)
        per[f"{name}_frames_not_used_by_g1"] = s["new_vs_g1"][w].sum(1)
    per.to_csv(out / "05c_issue_lasco_hourly_coverage.csv", index=False)

    summ = []
    for sp in SPLITS:
        for trig in (False, True):
            m = (per.split == sp) & (per.triggered | (not trig))
            if trig:
                m &= per.triggered
            wm = w[m.to_numpy()]
            for name, s in sims.items():
                o = s["own"][wm]
                a = s["age"][wm][~o]
                summ.append({"split": sp, "issues": "triggered" if trig else "all", "catalog": name, "n_issues": int(m.sum()),
                             "true_new_frame_pct": round(100 * float(o.mean()), 2),
                             "missing_slot_pct": round(100 * float((~o).mean()), 2),
                             "frame_without_valid_reference_pct": round(100 * float((s["own_np"][wm] & ~o).mean()), 2),
                             "carry_age_h_median": float(np.median(a)) if len(a) else None,
                             "carry_age_h_p90": float(np.percentile(a, 90)) if len(a) else None,
                             "carry_age_h_p95": float(np.percentile(a, 95)) if len(a) else None,
                             "carry_age_h_max": float(a.max()) if len(a) else None,
                             "longest_missing_run_h_max": int(per.loc[m, f"{name}_longest_missing_run_h"].max()),
                             "unique_frames_per_window_g2_mean": round(float(per.loc[m, f"{name}_own_of_96"].mean()), 2),
                             "own_frames_per_window_g1_mean": round(float(per.loc[m, "g1_lasco2h_own_of_48"].mean()), 2),
                             "g2_frames_not_used_by_g1_per_window_mean": round(float(per.loc[m, f"{name}_frames_not_used_by_g1"].mean()), 2)})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "gate_c_split_summary.csv", index=False)

    # ---- ST01-ST10: C2 columns into 06 ------------------------------------------------------------------------
    sel = pd.read_csv(data / "storm3h" / "event_profiles_w49" / "01_selected_events.csv", parse_dates=["t0"])
    s06 = pd.read_csv(out / "06_storm10_hourly_source_audit.csv")
    s06 = s06.drop(columns=[x for x in s06.columns if x.startswith("c2_") or x == "lasco_c2"])
    pi = per.set_index("issue_id")
    add = []
    for e in sel.itertuples():
        r = pi.loc[e.t0.strftime("%Y-%m-%dT%H:%MZ")]
        i = int((e.t0 - START) // H)
        o = sims["qcclean"]["own"][i - 96:i]
        a = np.where(o, 0, sims["qcclean"]["age"][i - 96:i])
        idx = sims["qcclean"]["own_idx"][i - 1]
        last_t = sims["qcclean"]["d"].t.iloc[idx] if idx >= 0 else None
        add.append({"st_id": e.st_id, "c2_g1_own_of_48": int(r.g1_lasco2h_own_of_48),
                    "c2_g1product_own_of_96": int(r.g1product_own_of_96), "c2_qcclean_own_of_96": int(r.qcclean_own_of_96),
                    "c2_qcclean_missing_pct": round(100 * float((~o).mean()), 1),
                    "c2_qcclean_carry_age_h_median": float(np.median(a[~o])) if (~o).any() else 0.0,
                    "c2_qcclean_carry_age_h_max": float(a.max()),
                    "c2_qcclean_longest_missing_run_h": int(r.qcclean_longest_missing_run_h),
                    "c2_qcclean_last_frame_tobs": last_t, "c2_qcclean_last_frame_age_h_at_t0": float(r.qcclean_last_frame_age_h),
                    "c2_frames_not_used_by_g1": int(r.qcclean_frames_not_used_by_g1)})
    s06.merge(pd.DataFrame(add), on="st_id").to_csv(out / "06_storm10_hourly_source_audit.csv", index=False)

    # ---- months where hourly adds little -----------------------------------------------------------------------
    mo = pd.DataFrame({"month": hours.to_period("M"), "own": sims["qcclean"]["own"]}).groupby("month").own.mean()
    mo = mo.rename("qcclean_true_new_frame_rate").reset_index()
    mo["low_cadence_lt_0.6"] = mo.qcclean_true_new_frame_rate < 0.6
    mo.to_csv(out / "gate_c_monthly_hourly_rate.csv", index=False)

    # ---- files: existence of every frame the hourly rule selects in cohort windows, and a FITS sample ---------
    used = np.unique(np.concatenate([sims[n]["own_idx"][w.ravel()] for n in ("qcclean",)]))
    used = used[used >= 0]
    paths = qcc.file_path.to_numpy()[used]
    with ThreadPoolExecutor(4) as ex:
        exists = np.array(list(ex.map(lambda p: (root / p).is_file(), paths)))
    missing = pd.DataFrame({"file_path": paths[~exists], "t_obs": qcc.t.to_numpy()[used][~exists]})
    missing.to_csv(out / "gate_c_missing_files.csv", index=False)
    pv_idx = with_prev(qcc.t.to_numpy())[0][used]
    rng = np.random.default_rng(0)
    pick = list(rng.choice(used, 30, replace=False))
    for e in sel[sel.st_id.isin(["ST01", "ST02", "ST03"])].itertuples():
        i = int((e.t0 - START) // H)
        pick += [x for x in sims["qcclean"]["own_idx"][i - 3:i] if x >= 0]
    from astropy.io import fits
    fs = []
    for k in pick:
        row = qcc.iloc[int(k)]
        try:
            with fits.open(root / row.file_path, memmap=False) as hd:
                a, h = hd[0].data, hd[0].header
                fs.append({"file_path": row.file_path, "t_obs": row.t, "read_ok": True, "shape": str(a.shape),
                           "bitpix": h.get("BITPIX"), "exptime_header": h.get("EXPTIME"), "exptime_db": row.exptime,
                           "zero_pixels": int((a == 0).sum()), "datazer_db": row.datazer, "nonfinite": int((~np.isfinite(a)).sum()),
                           "polar": h.get("POLAR"), "filter": h.get("FILTER"), "cdelt1": h.get("CDELT1"),
                           "crpix1": h.get("CRPIX1"), "crpix2": h.get("CRPIX2"), "crota1": h.get("CROTA1")})
        except Exception as err:  # report, do not stop
            fs.append({"file_path": row.file_path, "t_obs": row.t, "read_ok": False, "error": repr(err)[:200]})
    pd.DataFrame(fs).to_csv(out / "gate_c_fits_sample.csv", index=False)

    # ---- frame reuse: G1 takes the first frame after the even hour (offset ~ +5 s); compare the hourly rules ------
    t = qcc.t.to_numpy()
    _, okp = with_prev(t)
    el = np.flatnonzero(okp)
    k = np.searchsorted(t[el], hours.to_numpy(), side="left")
    first = np.where((k < len(el)) & (t[el[np.clip(k, 0, len(el) - 1)]] < (hours + H).to_numpy()), el[np.clip(k, 0, len(el) - 1)], -1)
    cached = set(st.file_path.map(lambda p: p.rsplit("/", 1)[-1]))
    reuse = {}
    for rule, idx in (("latest in slot", sims["qcclean"]["own_idx"]), ("earliest in slot", first)):
        sel_ = np.unique(idx[w.ravel()])
        sel_ = sel_[sel_ >= 0]
        names = qcc.filename.to_numpy()[sel_]
        inc = np.isin(names, list(cached))
        reuse[rule] = {"unique_frames_in_cohort_windows": int(len(sel_)), "in_g1_cache": int(inc.sum()),
                       "to_preprocess": int((~inc).sum()),
                       "age_at_slot_end_min_median": float(np.median(((hours + H).to_numpy()[idx >= 0] - t[idx[idx >= 0]])
                                                                     / np.timedelta64(1, "m")))}
    calib = json.loads((data / "frames1024" / "calibration.json").read_text())

    summary = {"catalog_rows_c2": len(cat), "g1_product_frames": int(len(g1p)), "qc_clean_frames": int(len(qcc)),
               "selected_frames_in_cohort_windows_qcclean": int(len(used)), "selected_files_missing": int((~exists).sum()),
               "selected_frames_with_predecessor_ok": int((pv_idx >= 0).sum()),
               "frame_reuse_by_rule": reuse,
               "fits_sample_read_ok": int(sum(r.get("read_ok", False) for r in fs)), "fits_sample": len(fs),
               "g1_running_difference": {"scale_counts_per_s": calib["lasco_c2_rd"]["scale"], "n": calib["lasco_c2_rd"]["n"],
                                         "rule": "rate = clip(counts, 0) / EXPTIME; d = rate(frame) - rate(predecessor 6-30 min "
                                                 "earlier); uint8 = to_uint8(d, -scale, scale); no vignetting, stray light, "
                                                 "roll or centre correction (level 0.5)"}}
    (out / "gate_c_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(json.dumps(summary, indent=1, default=str))
    print(g1q.to_string(index=False))
    print(yr.to_string(index=False))
    print(summ.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
