"""G2 pre-flight audit, Gate A: the frozen W49 / W50 cohort and its timestamps (work order 2026-12-08, inbox/20261208).

Read-only. Reads only frozen files (no database): the storm3h manifest and features in $GEOINDEX_DAILY_DATA/storm_trigger/,
their copies in the lead1-w41 pack, the pilot prediction files (issue times, triggered flags and observed targets only;
forecasts are not read into any output) and the ten event anchors of the W50 event profiles. Writes to
$GEOINDEX_DAILY_DATA/storm3h/g2_data_preflight_20261208/:

* 05_issue_manifest_reconciliation.csv  one row per cohort issue (use_24): issue UTC (the issue ID: the frozen files
                                        key on it), split, fold, episode, trigger, ST id, target and window timestamps,
                                        G1 coverage columns (3-hour solar wind, 2-hour LASCO; G2 hourly coverage comes
                                        in Gates B / C);
* gate_a_checks.csv                     every check with PASS / FAIL and its numbers;
* gate_a_boundary_issues.csv            boundary issues (first / last per split, year turnover, leap days, 00 / 03 UT);
* gate_a_first_trigger.csv              per triggered episode: first triggered issue in the cohort against the flag.

    python scripts/g2_gate_a.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402

CFG = Path(__file__).resolve().parent.parent / "configs" / "ap_lead1.yaml"
H = pd.Timedelta(hours=1)
BIN = 3 * H
N_HIST, N_HOURLY, N_TGT = 32, 96, 8
FROZEN = {"train": (26217, 502, 174), "val": (5578, 29, 18), "test": (11302, 383, 114)}   # W49: all / triggered / episodes


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    data = default_data_dir()
    st, pack = data / "storm_trigger", Path.home() / "Projects" / "GeoIndex" / "remote-packs" / "lead1-w41"
    out = data / "storm3h" / "g2_data_preflight_20261208"
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    # ---- provenance ------------------------------------------------------------------------------
    sums = dict(reversed(line.split(maxsplit=1)) for line in (pack / "SHA256SUMS").read_text().splitlines())
    for f in ("storm3h_issue_times.parquet", "storm3h_features.parquet", "storm3h_lasco_fill.parquet"):
        a, b, c = sha256(st / f), sha256(pack / "storm_trigger" / f), sums.get(f"./storm_trigger/{f}")
        check(f"sha256 {f}: share = pack = pack SHA256SUMS", a == b == c, a)
    envs = {g: (data / "storm3h" / f"pilot-{g}" / "env.txt").read_text() for g in ("g0", "g1")}
    commits = {g: [ln.split()[1] for ln in e.splitlines() if ln.startswith("commit")] for g, e in envs.items()}
    check("pilot commit (env.txt starts)", all(len(set(c)) == 1 for c in commits.values()),
          "; ".join(f"{g}: {sorted(set(c))}" for g, c in commits.items()))

    # ---- cohort ----------------------------------------------------------------------------------
    d = pd.read_parquet(st / "storm3h_issue_times.parquet")
    feat = pd.read_parquet(st / "storm3h_features.parquet")
    check("use_24 == use_48 == use_72", bool((d.use_24 == d.use_48).all() and (d.use_24 == d.use_72).all()),
          f"use_24 {int(d.use_24.sum())}, use_48 {int(d.use_48.sum())}, use_72 {int(d.use_72.sum())}")
    c = d[d.use_24].reset_index(drop=True)
    t = pd.DatetimeIndex(c.issue_time)
    check("issue times unique, sorted, on 3-hour boundaries", t.is_unique and t.is_monotonic_increasing
          and bool((t == t.floor("3h")).all()), f"{len(t)} issues, {t[0]} .. {t[-1]}")
    for s, (n_all, n_trig, n_ep) in FROZEN.items():
        g = c[c.split == s]
        got = (len(g), int(g.triggered.sum()), g[g.triggered].episode.nunique())
        check(f"counts {s} (all / triggered / episodes) = W49 {n_all} / {n_trig} / {n_ep}", got == (n_all, n_trig, n_ep),
              f"{got[0]} / {got[1]} / {got[2]}")
    last_in = (t - BIN).normalize()                         # UT date of the last input bin
    yr = last_in.year
    want = np.where(yr <= 2019, "train", np.where(yr <= 2021, "val", "test"))
    check("split = year of the last input bin (train 2010-09..2019, val 2020-21, test 2022-25)",
          bool((c.split.to_numpy() == want).all()) and bool((last_in[c.split == "train"] >= "2010-09-01").all())
          and bool((yr <= 2025).all()), f"mismatches {int((c.split.to_numpy() != want).sum())}")
    ep_tab = pd.read_csv(st / "01b_storm_episodes.csv")
    m = c[c.triggered].merge(ep_tab[["episode", "split"]], on="episode", how="left", suffixes=("", "_ep"))
    check("every triggered issue's episode is in 01b_storm_episodes with the same split",
          bool(m.split_ep.notna().all() and (m.split == m.split_ep).all()), f"{len(m)} triggered issues")

    # ---- match to the pilot that W49 scored --------------------------------------------------------
    n_all = n_trig = 0
    for g in ("g0", "g1"):
        for f in sorted((data / "storm3h" / f"pilot-{g}").glob("*_preds_*.npz")):
            z = np.load(f, allow_pickle=False)
            storm_only = "_storm_" in f.name                 # S0-S3 store the triggered issues only
            n_trig += storm_only
            n_all += not storm_only
            for s in ("val", "test"):
                cs = c[(c.split == s) & (c.triggered | (not storm_only))]
                ok = (len(z[f"t_{s}"]) == len(cs) and (pd.DatetimeIndex(z[f"t_{s}"]) == pd.DatetimeIndex(cs.issue_time)).all()
                      and (z[f"trig_{s}"] == cs.triggered.to_numpy()).all())
                if not ok:
                    check(f"pilot {f.name} {s}: times and trigger flags = manifest", False, f"{len(z[f't_{s}'])} rows")
    if not any(r["check"].startswith("pilot ") and r["result"] == "FAIL" for r in checks):
        check("pilot val / test issue times and trigger flags = manifest (all npz files)", n_all + n_trig > 0,
              f"{n_all} G0 / G1 files (all issues) and {n_trig} S0-S3 files (triggered issues); train is not stored "
              "in the npz and is reconciled through the manifest only")

    # ---- targets, trigger, windows ---------------------------------------------------------------
    idx = feat.index
    check("features index regular 3 h", bool((np.diff(idx.values) == np.timedelta64(3, "h")).all()),
          f"{idx[0]} .. {idx[-1]}")
    pos = idx.get_indexer(t)
    ap = feat["ap"].to_numpy()
    hist_ok = (pos - N_HIST >= 0) & (pos + N_TGT <= len(idx))
    win = pos[:, None] + np.arange(-N_HIST, 0)[None]
    tgt = pos[:, None] + np.arange(N_TGT)[None]
    c["n_3h_positions"] = N_HIST
    c["ap_hist_complete"] = ~np.isnan(ap[win]).any(1)
    xr = feat[["xray_mean_log", "xray_max_log"]]
    c["xray_hist_raw_complete"] = ~np.isnan(xr.to_numpy()[win]).any((1, 2))
    # frozen G1 rule (storm_inventory.py / storm3h_train.py): X-ray carried forward, causally, for up to ffill_days
    ffill_bins = 8 * yaml.safe_load(CFG.read_text())["ffill_days"]
    c["xray_hist_complete"] = ~np.isnan(xr.ffill(limit=ffill_bins).to_numpy()[win]).any((1, 2))
    c["target_complete"] = ~np.isnan(ap[tgt]).any(1)
    check("32 history bins and 8 target bins inside the features table", bool((pos >= 0).all() and hist_ok.all()), "")
    check(f"ap history, X-ray history (after the frozen causal carry-forward of {ffill_bins} bins), target complete",
          bool(c.ap_hist_complete.all() and c.xray_hist_complete.all() and c.target_complete.all()),
          f"ap {int(c.ap_hist_complete.sum())}, xray {int(c.xray_hist_complete.sum())}, target {int(c.target_complete.sum())}"
          f" of {len(c)}; raw X-ray gaps in the window: {int((~c.xray_hist_raw_complete).sum())} issues "
          f"({int((~c.xray_hist_raw_complete & c.triggered).sum())} triggered)")
    check("trigger_ap = ap of [t-3h, t); triggered = trigger_ap >= 48",
          bool(np.isclose(c.trigger_ap, ap[pos - 1]).all() and (c.triggered == (np.round(c.trigger_ap) >= 48)).all()), "")
    n_bad = 0
    for g in ("g0", "g1"):
        for f in sorted((data / "storm3h" / f"pilot-{g}").glob("*_preds_*.npz")):
            z = np.load(f, allow_pickle=False)
            for s in ("val", "test"):
                p = idx.get_indexer(pd.DatetimeIndex(z[f"t_{s}"]))
                n_bad += int((~np.isclose(z[f"y_{s}"], ap[p[:, None] + np.arange(N_TGT)[None]], atol=0.5)).any(1).sum())
    check("pilot observed targets y = ap of the 8 bins from t (|diff| <= 0.5)", n_bad == 0, f"{n_bad} issue rows differ")

    # ---- first trigger and the ten anchors --------------------------------------------------------
    trig = c[c.triggered]
    first_cohort = trig.groupby("episode").issue_time.min()
    flag = trig[trig.first_trigger].groupby("episode").issue_time.min()
    ft = pd.DataFrame({"first_issue_in_cohort": first_cohort, "first_trigger_flag_issue": flag}).rename_axis("episode")
    ft["split"] = trig.groupby("episode").split.first()
    ft["agree"] = ft.first_issue_in_cohort == ft.first_trigger_flag_issue
    ft.reset_index().to_csv(out / "gate_a_first_trigger.csv", index=False)
    check("first_trigger flag = first triggered issue of the episode within the cohort", bool(ft.agree.all()),
          f"disagree in {int((~ft.agree).sum())} of {len(ft)} episodes "
          f"(test {int((~ft.agree & (ft.split == 'test')).sum())}): the flagged issue was dropped by the image filter")
    w50 = pd.read_csv(data / "storm3h" / "event_profiles_w49" / "03b_episode_peak_eligibility.csv", parse_dates=["t0"])
    fc = first_cohort[ft.split == "test"]
    same = w50.set_index("episode").t0.reindex(fc.index) == fc
    check("W50 first issues of the 114 test episodes (03b) = first triggered issue in the cohort",
          len(w50) == len(fc) and bool(same.all()), f"{int(same.sum())} of {len(fc)} equal; W50 rows {len(w50)}")
    sel = pd.read_csv(data / "storm3h" / "event_profiles_w49" / "01_selected_events.csv", parse_dates=["t0"])
    ci = c.set_index("issue_time")
    rows = []
    for r in sel.itertuples():
        x = ci.loc[r.t0] if r.t0 in ci.index else None
        rows.append(x is not None and bool(x.triggered) and x.episode == r.episode and x.split == "test"
                    and first_cohort.get(r.episode) == r.t0)
    check("ST01-ST10: t0 in cohort, triggered, same episode, test, first triggered issue of the episode", all(rows),
          ", ".join(f"{s}={'ok' if ok else 'FAIL'}" for s, ok in zip(sel.st_id, rows)))

    # ---- reconciliation table ----------------------------------------------------------------------
    st_of = dict(zip(sel.t0, sel.st_id))
    r = pd.DataFrame({
        "issue_id": t.strftime("%Y-%m-%dT%H:%MZ"), "issue_utc": t, "split": c.split, "cv_fold": c.cv_fold,
        "episode_id": c.episode.astype("Int64"), "triggered": c.triggered, "first_trigger_in_cohort":
        c.triggered & (c.issue_time == c.episode.map(first_cohort)), "trigger_ap": c.trigger_ap,
        "st_id": c.issue_time.map(st_of), "trigger_bin_start_utc": t - BIN,
        "target_start_utc": t, "target_end_utc": t + N_TGT * BIN, "target_complete": c.target_complete,
        "hist3h_first_bin_start_utc": t - N_HIST * BIN, "n_3h_positions": N_HIST,
        "ap_hist_complete": c.ap_hist_complete, "xray_hist_complete": c.xray_hist_complete,
        "xray_hist_raw_complete": c.xray_hist_raw_complete,
        "hourly_first_slot_start_utc": t - N_HOURLY * H, "hourly_last_slot_end_utc": t, "n_hourly_positions": N_HOURLY,
        "peak_class": c.peak_class, "driver": c.driver,
        **{f"g1_sw3h_frac_{v}": c[f"sw_frac_{v}"] for v in ("vsw", "np", "tp", "by_gsm", "bz_gsm", "f")},
        "g1_sw3h_last_bin_ok": c.sw_last_bin_ok, "g1_lasco2h_own": c.lasco_own.astype(int),
        "g1_lasco2h_earlier": c.lasco_earlier.astype(int), "g1_lasco2h_neutral": c.lasco_neutral.astype(int)})
    check("hourly window: 96 slots [t-96h, t), last slot ends at t, aligned to the 3-hour grid (3 slots a bin)",
          bool((r.hourly_first_slot_start_utc == r.hist3h_first_bin_start_utc).all()),
          "by construction (timestamps written, not measured); hourly coverage is Gates B / C")
    check("all cohort issues kept (no row dropped)", len(r) == sum(v[0] for v in FROZEN.values()), f"{len(r)} rows")
    r.to_csv(out / "05_issue_manifest_reconciliation.csv", index=False, float_format="%.4f")

    # ---- boundary issues ---------------------------------------------------------------------------
    picks = []
    for s in ("train", "val", "test"):
        g = r[r.split == s]
        picks += [(f"first {s}", g.issue_utc.min()), (f"last {s}", g.issue_utc.max())]
    for y in range(2011, 2026):
        for hh in (0, 3):
            picks.append((f"year turnover {y} {hh:02d} UT", pd.Timestamp(f"{y}-01-01 {hh:02d}:00")))
    for y in (2012, 2016, 2020, 2024):
        for hh in (0, 3):
            picks.append((f"leap day {y} {hh:02d} UT", pd.Timestamp(f"{y}-02-29 {hh:02d}:00")))
            picks.append((f"day after leap day {y} {hh:02d} UT", pd.Timestamp(f"{y}-03-01 {hh:02d}:00")))
    picks += [(f"{s} anchor", t0) for s, t0 in zip(sel.st_id, sel.t0)]
    ri = r.set_index("issue_utc")
    b = pd.DataFrame([{"case": k, "issue_utc": ts, "in_cohort": ts in ri.index,
                       **(ri.loc[ts, ["split", "episode_id", "triggered", "trigger_bin_start_utc", "target_end_utc",
                                      "hourly_first_slot_start_utc", "hourly_last_slot_end_utc"]].to_dict()
                          if ts in ri.index else {})} for k, ts in picks])
    b.to_csv(out / "gate_a_boundary_issues.csv", index=False)

    ck = pd.DataFrame(checks)
    ck.to_csv(out / "gate_a_checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 140)
    print(ck.to_string(index=False))
    print(f"wrote {out}")
    return 0 if (ck.result == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
