"""G2 pre-flight audit, Gate D: storage, I/O and pipeline sizing on this device (work order 2026-12-08, inbox/20261208).

No training node is assumed (owner's decision 2026-12-09): node-specific items (GPU memory, loader throughput, quotas,
permissions) stay open. This script measures what can be measured here and computes sizes from counts:

* unique frames the G2 windows need (C2 hourly from Gate C's rule, SDO 6-hourly from the cohort) against the
  per-issue duplicated layout;
* cache sizes at the model's input size (uint8 1024^2, as G1) and lossless compression ratios on sampled frames
  (zlib; Blosc-zstd / Blosc-lz4 through numcodecs);
* random-read time of cached 1 MiB frames from the NAS share (this device's mount);
* preprocessing time of new C2 running-difference frames (FITS pair from the archive -> uint8), single process,
  output to a scratch folder that is deleted.

    source ~/.research_env && python scripts/g2_gate_d.py --scratch <dir>
"""
import argparse
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.db import connect  # noqa: E402
from geoindex_daily.frames import cache_path, lasco_running_difference, load_frame  # noqa: E402

MIB = 1 << 20
NPY = 1024 * 1024 + 128                                       # one uint8 1024^2 .npy file
SDO = ("aia193", "aia211", "hmi_m45")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scratch", required=True)
    p.add_argument("--n-read", type=int, default=200)
    p.add_argument("--n-compress", type=int, default=60)
    p.add_argument("--n-prep", type=int, default=30)
    p.add_argument("--seed", type=int, default=0, help="a new seed draws files not read before (cold NAS reads)")
    args = p.parse_args()
    data = default_data_dir()
    out = data / "storm3h" / "g2_data_preflight_20261208"
    cache = Path.home() / "Projects" / "GeoIndex" / "remote-packs" / "lead1-w41" / "frames1024"   # G1's frame cache of record
    root = Path(os.environ["RESEARCH_ARCHIVE_ROOT"])
    rng = np.random.default_rng(args.seed)
    res = {}

    # ---- unique frames against duplicated windows -----------------------------------------------------
    c = pd.read_parquet(data / "storm_trigger" / "storm3h_issue_times.parquet")
    c = c[c.use_24]
    t = pd.DatetimeIndex(c.issue_time)
    last = (t - pd.Timedelta(1, "us")).floor("6h")                    # storm.image_slot_times: slots strictly before t
    sdo_slots = pd.DatetimeIndex(np.unique((last.values[:, None]
                                            - (np.arange(16) * 6).astype("timedelta64[h]")[None]).ravel()))
    have = {ch: int(sum(cache_path(cache, ch, s).exists() for s in sdo_slots)) for ch in SDO}
    gc = json.loads((out / "gate_c_summary.json").read_text())
    reuse = gc["frame_reuse_by_rule"]
    n_c2 = reuse["latest in slot"]["unique_frames_in_cohort_windows"]
    res["unique_frames"] = {"c2_hourly_latest_rule": n_c2, "c2_to_preprocess_latest_rule": reuse["latest in slot"]["to_preprocess"],
                            "c2_to_preprocess_earliest_rule": reuse["earliest in slot"]["to_preprocess"],
                            "sdo_6h_slots_in_windows": len(sdo_slots), "sdo_cached_per_channel": have,
                            "issues": len(t)}
    per_issue_frames = 96 + 3 * 16
    res["sizes_GiB"] = {
        "per_issue_duplicated_uint8_1024": round(len(t) * per_issue_frames * NPY / 2**30, 1),
        "unique_c2_hourly_uint8_1024": round(n_c2 * NPY / 2**30, 1),
        "unique_sdo_uint8_1024_3ch": round(3 * len(sdo_slots) * NPY / 2**30, 1),
        "unique_c2_hourly_uint8_256": round(n_c2 * (256 * 256 + 128) / 2**30, 2),
        "unique_sdo_uint8_256_3ch": round(3 * len(sdo_slots) * (256 * 256 + 128) / 2**30, 2),
        "manifest_int32_index_96_plus_48": round(len(t) * per_issue_frames * 4 / 2**30, 3)}

    # ---- compression of sampled frames ------------------------------------------------------------------
    import numcodecs
    codecs = {"zlib6": lambda a: len(zlib.compress(a.tobytes(), 6)),
              "blosc_zstd5_shuffle": lambda a: len(numcodecs.Blosc("zstd", 5, numcodecs.Blosc.SHUFFLE).encode(a)),
              "blosc_lz4_5_shuffle": lambda a: len(numcodecs.Blosc("lz4", 5, numcodecs.Blosc.SHUFFLE).encode(a))}
    comp = []
    for ch in ("lasco_c2_rd12f",) + SDO:
        files = sorted(f for f in (cache / ch).glob("*/*.npy") if not f.is_symlink())
        for f in rng.choice(files, min(args.n_compress, len(files)), replace=False):
            a = np.load(f)
            comp.append({"channel": ch, **{k: fn(a) / a.nbytes for k, fn in codecs.items()}})
    comp = pd.DataFrame(comp)
    res["compression_ratio_mean"] = comp.groupby("channel").mean().round(3).to_dict(orient="index")

    # ---- random reads from the NAS cache ---------------------------------------------------------------
    files = sorted(f for f in (cache / "lasco_c2_rd12f").glob("*/*.npy") if not f.is_symlink())
    pick = rng.choice(files, args.n_read, replace=False)
    t0 = time.perf_counter()
    for f in pick:
        np.load(f)
    dt = time.perf_counter() - t0
    res["nas_random_read"] = {"files": len(pick), "seconds": round(dt, 2), "ms_per_frame": round(1000 * dt / len(pick), 1),
                              "MiB_per_s": round(len(pick) * NPY / MIB / dt, 1), "workers": 1, "seed": args.seed,
                              "note": "first read of each file on this device (no page cache), NAS mount"}

    # ---- preprocessing of new running-difference frames --------------------------------------------------
    q = ("select t_obs at time zone 'UTC', file_path from header.lasco_lev05 where detector = 'C2' and filter = 'Orange' "
         "and naxis1 = 1024 and polar = 'Clear' and t_obs >= '2010-09-01' and t_obs < '2026-01-01' order by 1")
    with connect("swpy_header", timeout=60) as conn:
        cur = conn.cursor()
        cur.execute(q)
        cat = pd.DataFrame(cur.fetchall(), columns=["t", "fp"])
    tt = pd.to_datetime(cat.t).to_numpy()
    j = np.searchsorted(tt, tt - np.timedelta64(6, "m"), side="right") - 1
    ok = np.flatnonzero((j >= 0) & (tt[np.clip(j, 0, None)] >= tt - np.timedelta64(30, "m")))
    sel = rng.choice(ok, args.n_prep, replace=False)
    pairs = [(None, cat.fp.iloc[k], cat.fp.iloc[j[k]]) for k in sel]
    scale = json.loads((data / "frames1024" / "calibration.json").read_text())["lasco_c2_rd"]["scale"]   # G1 calibration of record (the pack has none)
    scratch = Path(args.scratch) / "g2_gate_d_prep"
    scratch.mkdir(parents=True, exist_ok=True)
    times, nbytes = [], 0
    for i, (_, fp, prev) in enumerate(pairs):
        t1 = time.perf_counter()
        cur_d, cur_h = load_frame(root / fp)
        prv_d, prv_h = load_frame(root / prev)
        rd = lasco_running_difference(cur_d, cur_h["EXPTIME"], prv_d, prv_h["EXPTIME"], scale)
        np.save(scratch / f"{i}.npy", rd)
        times.append(time.perf_counter() - t1)
        nbytes += (root / fp).stat().st_size + (root / prev).stat().st_size
    shutil.rmtree(scratch)
    tm = np.array(times)
    res["rd_preprocess_single_process"] = {"pairs": len(tm), "seed": args.seed, "s_per_frame_median": round(float(np.median(tm)), 3),
                                           "s_per_frame_mean": round(float(tm.mean()), 3),
                                           "MiB_read_per_frame": round(nbytes / len(tm) / MIB, 2)}
    for rule in ("latest", "earliest"):
        n = res["unique_frames"][f"c2_to_preprocess_{rule}_rule"]
        res[f"rd_preprocess_estimate_{rule}_rule"] = {
            "frames": n, "hours_1_process": round(n * tm.mean() / 3600, 1),
            "hours_4_processes_if_cpu_bound": round(n * tm.mean() / 3600 / 4, 1),
            "nas_read_GiB": round(n * nbytes / len(tm) / 2**30, 1), "cache_written_GiB": round(n * NPY / 2**30, 1)}

    # ---- per-sample sizes ------------------------------------------------------------------------------
    res["per_sample"] = {"g1_uint8_MiB": round((48 + 48) * NPY / MIB, 1), "g2_uint8_MiB": round(per_issue_frames * NPY / MIB, 1),
                         "g2_float32_MiB": round(per_issue_frames * 1024 * 1024 * 4 / MIB, 1),
                         "g2_ts_hourly_96x16_float32_KiB": round(96 * 16 * 4 / 1024, 1),
                         "g2_ts_3h_32x3_float32_KiB": round(32 * 3 * 4 / 1024, 2),
                         "g1_measured_epoch_s": 770, "g1_epoch_samples": 6000 + 5578,
                         "g1_measured_samples_per_s": round((6000 + 5578) / 770, 1),
                         "g1_implied_read_MiB_per_s": round((6000 + 5578) / 770 * (48 + 48) * NPY / MIB, 0),
                         "g2_same_rate_read_MiB_per_s": round((6000 + 5578) / 770 * per_issue_frames * NPY / MIB, 0)}
    (out / "gate_d_measurements.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
