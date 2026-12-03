"""Gate A of the storm-triggered work order (2026-12-03, inbox/20261204): sample inventory and input QC, no training.

Issue times and the trigger are defined in geoindex_daily/storm.py: the trigger is the ap of the last completed
3-hour bin, ≥ 48, here the definitive GFZ ap (retrospective Level 1, not a near-real-time replay). Three schedules:

* daily00     — the existing issue days (ap3h_train.py: l5's days with complete 3-hour data), issued at 00 UT;
* every3h     — every bin boundary whose L = 4 days of ap and X-ray and whose target are complete (no image check);
* every3h_img — every3h restricted to issue times whose last full UT day is one of the daily00 issue days (a proxy
                for image availability; a 3-hourly image window is not defined yet).

An issue time belongs to the split of the UT date of its last input bin (the daily convention: issue day t, issued at
00 UT of t + 1). Storm episodes: bins with ap ≥ 48, merged when less than --gap-hours apart. Solar wind: OMNI 1-minute
from the `swpy_data` database, 3-hour means of 5-minute means; coverage = valid 5-minute slots of 36; a bin is valid
for a variable at coverage ≥ --min-coverage. `sw_strict` marks issue times whose 32 input bins are all valid in the six SW-C variables.
Driver labels (CME / HSS / mixed / unknown) are after-the-fact DONKI annotations and exist for 2022–2025 only.

    python scripts/storm_inventory.py --issue-data ~/Projects/GeoIndex/datasets/cache/daily
                                                 # → $GEOINDEX_DAILY_DATA/storm_trigger/, features_sw_3h.parquet

Outputs: 01_storm_sample_inventory.csv (long table), 01b_storm_episodes.csv, 01c_episode_gap_sensitivity.csv,
02_input_variable_qc.csv, issue_times_<schedule>.parquet.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ap3h_train import l5_issue_days  # noqa: E402
from geoindex_daily.ap3h import BINS, windows_3h  # noqa: E402
from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.db import connect  # noqa: E402
from geoindex_daily.storm import BIN, SLOTS_PER_BIN, SW_C, SW_VARS, THRESHOLD, eligible, episodes, load_omni_3h, longest_gap, trigger_ap  # noqa: E402

L_DAYS, HORIZONS = 4, (24, 48, 72)
XCOLS = ["ap", "xray_mean_log", "xray_max_log"]
CLASSES = [(48, 67, "48-66"), (67, 132, "67-131"), (132, np.inf, ">=132")]


def ap_class(v: pd.Series) -> pd.Series:
    out = pd.Series("", index=v.index, dtype=object)
    for lo, hi, name in CLASSES:
        out[(v >= lo) & (v < hi)] = name
    return out


def split_of(day: pd.DatetimeIndex, spec: dict) -> np.ndarray:
    out = np.full(len(day), "", dtype=object)
    for name in ("train", "val", "test"):
        out[(day >= pd.Timestamp(spec[name][0])) & (day <= pd.Timestamp(spec[name][1]))] = name
    return out


def drivers(ep: pd.DataFrame, ips: pd.DataFrame, hss: pd.DataFrame) -> list[str]:
    """CME: a CME-linked DONKI shock at Earth in [start − 48 h, end]; HSS: a DONKI high-speed stream there."""
    shock = ips[ips.linked_cmes != ""].shock_time
    out = []
    for s, e in zip(ep.start, ep.end):
        if s < pd.Timestamp("2022-01-01"):
            out.append("not annotated")
            continue
        lo = s - pd.Timedelta(hours=48)
        c, h = ((shock >= lo) & (shock <= e)).any(), ((hss.hss_time >= lo) & (hss.hss_time <= e)).any()
        out.append("mixed" if c and h else "CME" if c else "HSS" if h else "unknown")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "ap_lead1.yaml"))
    p.add_argument("--gap-hours", type=int, default=24)
    p.add_argument("--min-coverage", type=float, default=0.6)
    p.add_argument("--out", default=None)
    p.add_argument("--issue-data", default=None, help="directory with the slot tables and frames1024/ that define the "
                   "daily issue days (default: the data dir; since 2026-12 they sit in datasets/cache/daily)")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = default_data_dir()
    out = Path(args.out) if args.out else data / "storm_trigger"
    out.mkdir(parents=True, exist_ok=True)
    spec, period = cfg["splits"]["A"], cfg["period"]

    f3 = pd.read_parquet(data / "features_3h.parquet")
    f3[XCOLS[1:]] = f3[XCOLS[1:]].ffill(limit=BINS * cfg["ffill_days"])           # as ap3h_train.py
    ap, trig = f3["ap"], trigger_ap(f3["ap"])

    sw_path = data / "features_sw_3h.parquet"
    if sw_path.exists():
        sw = pd.read_parquet(sw_path)
    else:
        with connect("swpy_data", timeout=30) as conn:
            sw = load_omni_3h(conn, str(f3.index[0]), str(f3.index[-1] + BIN))
        sw.to_parquet(sw_path)
    cov = (sw[[f"n_{n}" for n in SW_VARS]] / SLOTS_PER_BIN).set_axis(list(SW_VARS), axis=1).reindex(f3.index).fillna(0)
    valid = cov >= args.min_coverage
    swc_ok = valid[SW_C].all(axis=1).astype(int)
    n_in = BINS * L_DAYS
    sw_frac = swc_ok.rolling(n_in, min_periods=n_in).mean().shift(1)             # over the input bins [t − 4 d, t)

    ep = episodes(ap, args.gap_hours)
    bin_ep = ep.attrs["bin_episode"]

    # ---- issue times per schedule ------------------------------------------------------------
    f3t = f3.assign(ap_t=np.log1p(f3["ap"]))
    idata = Path(args.issue_data) if args.issue_data else data
    days = l5_issue_days(cfg, idata, idata / "frames1024", cfg["lasco12f"])
    X7, Y = windows_3h(f3t, days, 7, BINS)
    days = days[~np.isnan(X7).any(axis=(1, 2)) & ~np.isnan(Y).any(axis=1)]
    elig = {h: eligible(f3, XCOLS, n_in, h // 3) for h in HORIZONS}
    last_day = (f3.index - BIN).normalize()                                       # UT date of the last input bin
    in_period = (last_day >= pd.Timestamp(period[0])) & (last_day <= pd.Timestamp(period[1]))
    t3 = f3.index[elig[24].to_numpy() & in_period]
    sched = {"daily00": pd.DatetimeIndex(days + pd.Timedelta(days=1)), "every3h": t3,
             "every3h_img": t3[(t3.floor("D") - pd.Timedelta(days=1)).isin(days)]}
    frames = {}
    for name, t in sched.items():
        d = pd.DataFrame({"issue_time": t, "split": split_of((t - BIN).normalize(), spec), "trigger_ap": trig.reindex(t).to_numpy()})
        d["triggered"] = d.trigger_ap >= THRESHOLD
        d["episode"] = bin_ep.reindex(t - BIN).to_numpy()
        d["first_trigger"] = d.triggered & ~d.episode.where(d.triggered).duplicated()
        for h in HORIZONS:
            d[f"elig_{h}"] = elig[h].reindex(t).to_numpy()
        d["sw_valid_frac"] = sw_frac.reindex(t).to_numpy()
        d["sw_strict"] = d.sw_valid_frac == 1.0
        d.to_parquet(out / f"issue_times_{name}.parquet")
        frames[name] = d
    n = frames["daily00"].split.value_counts()
    print(f"daily00 issue days: train {n['train']} val {n['val']} test {n['test']} (expected 2975 / 646 / 1273)")

    # ---- episodes ----------------------------------------------------------------------------
    ep["split"] = split_of((ep.start).dt.normalize(), spec)
    lo, hi = ep.start - pd.Timedelta(days=L_DAYS), ep.end + pd.Timedelta(hours=72)
    ep["crosses_split"] = split_of(lo.dt.normalize(), spec) != split_of((hi - BIN).dt.normalize(), spec)
    ep["peak_class"] = ap_class(ep.peak_ap)
    ev = data / "events"
    ep["driver"] = drivers(ep, pd.read_parquet(ev / "donki_ips_earth.parquet"), pd.read_parquet(ev / "donki_hss_earth.parquet"))
    w47 = pd.read_csv(data / "physical_analysis" / "event_list_input.txt", sep=r"\s+", header=None,
                      names=["id", "from", "to", "shock"], parse_dates=["from", "to"])
    ep["w47_event"] = [";".join(w47.id[(w47["from"] < e) & (w47["to"] + pd.Timedelta(days=1) > s)]) for s, e in zip(ep.start, ep.end)]
    for name, d in frames.items():
        g = d[d.triggered].groupby("episode")
        ep[f"n_trig_{name}"] = g.size().reindex(ep.episode).fillna(0).astype(int).to_numpy()
        ep[f"first_issue_{name}"] = g.issue_time.min().reindex(ep.episode).to_numpy()
    for i, (s, e) in enumerate(zip(ep.start, ep.end)):                            # solar wind around the episode
        w = valid.loc[s - pd.Timedelta(hours=24): e - BIN]
        ep.loc[i, "sw_c_valid_frac"] = w[SW_C].all(axis=1).mean()
        ep.loc[i, "sw_c_longest_gap_bins"] = longest_gap(w[SW_C].all(axis=1).to_numpy())
        for v in SW_VARS:
            ep.loc[i, f"valid_frac_{v}"] = w[v].mean()
    ep = ep[ep.split != ""].reset_index(drop=True)
    ep.to_csv(out / "01b_storm_episodes.csv", index=False, float_format="%.3f")

    sens = []
    for gap in (12, 24, 48):
        e = episodes(ap, gap)
        e["split"] = split_of(e.start.dt.normalize(), spec)
        sens.append({"gap_hours": gap, **{s: int((e.split == s).sum()) for s in ("train", "val", "test")}})
    pd.DataFrame(sens).to_csv(out / "01c_episode_gap_sensitivity.csv", index=False)

    # ---- inventory ---------------------------------------------------------------------------
    sn = pd.read_parquet(data / "daily_index_gfz.parquet")["sn"]
    sn_year = sn.groupby(sn.index.year).mean()
    epi = ep.set_index("episode")
    rows = []
    for name, d in frames.items():
        d = d.assign(year=(d.issue_time - BIN).dt.year, trigger_class=ap_class(d.trigger_ap),
                     peak_class=d.episode.map(epi.peak_class), driver=d.episode.map(epi.driver))
        for h in HORIZONS:
            dh = d[d[f"elig_{h}"]]
            for split in ("train", "val", "test"):
                ds = dh[dh.split == split]
                for by in ("all", "year", "trigger_class", "peak_class", "driver"):
                    groups = [("all", ds)] if by == "all" else list(ds[ds.triggered | (by == "year")].groupby(by))
                    for key, g in groups:
                        t = g[g.triggered]
                        rows.append({
                            "schedule": name, "horizon_h": h, "split": split, "by": by, "group": key,
                            "n_issues": len(g) if by in ("all", "year") else np.nan,
                            "n_triggered": len(t), "n_first_trigger": int(t.first_trigger.sum()),
                            "n_episodes": t.episode.nunique(),
                            "n_triggered_sw_strict": int(t.sw_strict.sum()),
                            "n_episodes_sw_strict": t[t.sw_strict].episode.nunique(),
                            "sw_valid_frac_mean": t.sw_valid_frac.mean(),
                            "sunspot_number_mean": sn_year.get(key, np.nan) if by == "year" else np.nan})
    inv = pd.DataFrame(rows)
    inv.to_csv(out / "01_storm_sample_inventory.csv", index=False, float_format="%.3f")

    # ---- input QC ----------------------------------------------------------------------------
    qc = []
    bin_split = split_of(f3.index.normalize(), spec)
    storm_bin = (ap >= THRESHOLD).to_numpy()
    for v, (col, unit, frame) in SW_VARS.items():
        for split in ("train", "val", "test"):
            m = bin_split == split
            c = cov.loc[m, v]
            qc.append({"variable": v, "source": f"swpy_data.df_omni_1min.{col}", "unit": unit, "frame": frame,
                       "fill_values": "NULL in the table", "aggregation": "mean of 5-min means per UTC 3-h bin; coverage = valid 5-min slots / 36",
                       "split": split, "n_bins": int(m.sum()),
                       **{f"frac_bins_cov_ge_{int(100 * th)}": (c >= th).mean() for th in (0.5, 0.6, 0.8)},
                       "frac_bins_empty": (c == 0).mean(), "median_coverage": c.median(),
                       "longest_gap_bins": longest_gap(valid.loc[m, v].to_numpy()),
                       "n_storm_bins": int((m & storm_bin).sum()),
                       "frac_storm_bins_valid": valid.loc[m & storm_bin, v].mean()})
    pd.DataFrame(qc).to_csv(out / "02_input_variable_qc.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(inv[(inv.by == "all")].drop(columns=["by", "group", "sunspot_number_mean"]).to_string(index=False))
    print(pd.DataFrame(sens).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
