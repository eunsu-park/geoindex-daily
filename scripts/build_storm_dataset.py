"""Gate B dataset of the storm-triggered work order (2026-12-03): every-3-hour issue times with causal inputs.

Decisions of 2026-12-04 on the Gate A memo (vault `planning/storm-trigger-gate-a.md` §6): every-3-hour schedule; the
image window slides over the existing slots; missing solar wind is masked and the full triggered cohort is kept;
checkpoints are selected by storm-blocked cross-validation inside the training and validation years.

Reads the Gate A outputs (scripts/storm_inventory.py: issue_times_every3h.parquet, 01b_storm_episodes.csv,
features_sw_3h.parquet), the frozen features_3h.parquet, the frame cache and the LASCO fill table, and DONKI shocks
and high-speed streams from `swpy_data` (after-the-fact driver labels, all years). Writes to
$GEOINDEX_DAILY_DATA/storm_trigger/:

* storm3h_features.parquet   per 3-hour bin: ap, X-ray mean / maximum (log10), the seven solar wind variables
                             (NaN below --min-coverage), their coverage cov_<v> and mask m_<v>;
* storm3h_lasco_fill.parquet per LASCO slot: own frame, the nearest earlier slot within 24 h, or neutral (causal_fill);
* storm3h_issue_times.parquet per issue time: split, cv_fold, trigger, episode and its peak class and driver, target
                             eligibility, image completeness (img_ok: the 4 L SDO slots before t cached in all three
                             channels), LASCO fill counts and solar wind coverage of the window; `use_24/48/72` marks
                             the samples of each horizon;
* 03_dataset_summary.csv     counts per split and per fold.

Image slots of an issue time t are the slots strictly before t (storm.image_slot_times), so every frame is at or
before t; at 00 UT this is the window of the daily schedule.

    python scripts/build_storm_dataset.py --issue-data ~/Projects/GeoIndex/remote-packs/lead1-w41
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.ap3h import BINS  # noqa: E402
from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.db import connect  # noqa: E402
from geoindex_daily.storm import (CV_FOLDS, SW_C, SW_VARS, causal_fill, cv_fold, cv_train_mask, episode_drivers,  # noqa: E402
                                  load_donki_drivers, sw_inputs, window_complete)

L_DAYS = 4


def cached_slots(cache_dir: Path, channel: str) -> set:
    """Slot times with a cached frame, from the file names (<YYYY>/<YYYYMMDD_HH>.npy)."""
    names = [n[:-4] for y in sorted(os.listdir(cache_dir / channel)) if y.isdigit()
             for n in os.listdir(cache_dir / channel / y) if n.endswith(".npy")]
    return set(pd.to_datetime(names, format="%Y%m%d_%H"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "ap_lead1.yaml"))
    p.add_argument("--min-coverage", type=float, default=0.6)
    p.add_argument("--issue-data", default=None, help="directory with frames1024/ and the LASCO fill table "
                   "(default: the data dir)")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    lcfg = cfg["lasco12f"]
    data = default_data_dir()
    out = data / "storm_trigger"
    idata = Path(args.issue_data) if args.issue_data else data
    cache = idata / "frames1024"

    # ---- features ------------------------------------------------------------------------------
    f3 = pd.read_parquet(data / "features_3h.parquet")[["ap", "xray_mean_log", "xray_max_log"]]
    sw = sw_inputs(pd.read_parquet(data / "features_sw_3h.parquet").reindex(f3.index), args.min_coverage)
    feat = f3.join(sw)
    feat.to_parquet(out / "storm3h_features.parquet")

    # ---- image slots ---------------------------------------------------------------------------
    sdo_step, las_step = 24 // len(cfg["slot_hours"]), 24 // len(lcfg["slot_hours"])
    grid = pd.date_range(feat.index[0], feat.index[-1], freq=f"{sdo_step}h")
    sdo_ok = pd.Series(True, index=grid)
    for ch in lcfg["sdo_channels"]:
        sdo_ok &= grid.isin(cached_slots(cache, ch))
    prev = pd.read_parquet(idata / lcfg["prev_file"]).set_index("slot_time")
    lgrid = pd.date_range(prev.index[0], prev.index[-1], freq=f"{las_step}h")
    own = (prev.fill.reindex(lgrid) == "own") & lgrid.isin(cached_slots(cache, lcfg["channel"]))
    fill = causal_fill(own)
    fill.to_parquet(out / "storm3h_lasco_fill.parquet", index=False)
    old = prev.fill.reindex(lgrid).to_numpy()
    print("LASCO slots: " + ", ".join(f"{k} {v}" for k, v in fill.fill.value_counts().items())
          + f"; daily rule filled from a later slot: {int((prev.source_slot > prev.index).sum())}, "
          f"neutral in the daily rule: {int((old == 'neutral').sum())}")

    # ---- issue times ---------------------------------------------------------------------------
    d = pd.read_parquet(out / "issue_times_every3h.parquet")
    t = pd.DatetimeIndex(d.issue_time)
    n_sdo, n_las = L_DAYS * len(cfg["slot_hours"]), L_DAYS * len(lcfg["slot_hours"])
    d["img_ok"] = window_complete(sdo_ok, t, n_sdo, sdo_step)
    last = (t - pd.Timedelta(1, "us")).floor(f"{las_step}h")
    kind = fill.set_index("slot_time").fill
    for k in ("own", "earlier", "neutral"):
        d[f"lasco_{k}"] = (kind == k).astype(int).rolling(n_las, min_periods=n_las).sum().reindex(last).to_numpy()
    d["lasco_ok"] = d.lasco_own.notna()                       # the fill table covers the whole window
    n_in = BINS * L_DAYS
    for v in SW_VARS:
        d[f"sw_frac_{v}"] = feat[f"m_{v}"].rolling(n_in, min_periods=n_in).mean().shift(1).reindex(t).to_numpy()
    d["sw_last_bin_ok"] = feat[[f"m_{v}" for v in SW_C]].all(axis=1).shift(1).reindex(t).to_numpy(bool)
    d["cv_fold"] = cv_fold(t)
    for h in (24, 48, 72):
        d[f"use_{h}"] = d[f"elig_{h}"] & d.img_ok & d.lasco_ok

    ep = pd.read_csv(out / "01b_storm_episodes.csv", parse_dates=["start", "end"])
    with connect("swpy_data", timeout=30) as conn:
        shocks, hss = load_donki_drivers(conn)
    ep["driver_db"] = episode_drivers(ep, shocks, hss)
    test = ep.split == "test"
    print(f"driver labels from the database: {ep.driver_db.value_counts().to_dict()}; test episodes equal to the "
          f"Gate A labels: {int((ep.driver_db == ep.driver)[test].sum())} of {int(test.sum())}")
    epi = ep.set_index("episode")
    d["peak_class"], d["driver"] = d.episode.map(epi.peak_class), d.episode.map(epi.driver_db)
    d.to_parquet(out / "storm3h_issue_times.parquet", index=False)
    ep[["episode", "start", "end", "peak_ap", "split", "peak_class", "driver", "driver_db"]].to_csv(
        out / "03b_episode_drivers.csv", index=False)

    # ---- summary -------------------------------------------------------------------------------
    rows = []

    def count(name, g):
        tr = g[g.triggered]
        rows.append({"group": name, "n_origins": len(g), "n_triggered": len(tr), "n_episodes": tr.episode.nunique(),
                     "n_episodes_peak_ge_132": tr[tr.peak_class == ">=132"].episode.nunique(),
                     **{f"n_trig_{k}": int((tr.driver == k).sum()) for k in ("CME", "HSS", "mixed", "unknown")},
                     "trig_sw_last_bin_ok": int(tr.sw_last_bin_ok.sum()),
                     "trig_sw_c_frac_mean": tr[[f"sw_frac_{v}" for v in SW_C]].mean().mean(),
                     "trig_lasco_filled_slots_mean": (tr.lasco_earlier + tr.lasco_neutral).mean()})

    for h in (24, 48, 72):
        u = d[d[f"use_{h}"]]
        for s in ("train", "val", "test"):
            count(f"H{h} split {s}", u[u.split == s])
        if h == 24:
            for k in range(CV_FOLDS):
                count(f"H24 cv fold {k} (validation)", u[u.cv_fold == k])
                m = cv_train_mask(pd.DatetimeIndex(u.issue_time), u.cv_fold.to_numpy(), k)
                count(f"H24 cv fold {k} (training, purged)", u[m])
    s = pd.DataFrame(rows)
    s.to_csv(out / "03_dataset_summary.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(s.to_string(index=False))
    lost = d[d.elig_24 & ~d.use_24]
    print(f"eligible by ap / X-ray but without a complete image window: {len(lost)} ({int(lost.triggered.sum())} triggered)")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
