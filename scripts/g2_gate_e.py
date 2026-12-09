"""G2 pre-flight audit, Gate E: metadata and alignment smoke test (work order 2026-12-08, inbox/20261208).

Inspection only, never used to fit or tune anything. Builds the G2 inputs in memory for four issues (ST01, ST02, ST03
of the W50 event profiles and one quiet issue chosen by a fixed rule from inputs only) and checks timestamps and
shapes. The rules are the proposals of Gates B and C (not approved): hourly OMNI values with masks under the 5-minute
slot rule (the minute rule is recorded beside it), hourly C2 running difference from the latest frame in the slot
with a predecessor 6-30 min earlier and no fill (mask 0, neutral 127), SDO frames from G1's cache, ap / X-ray from
the frozen 3-hour table with G1's causal X-ray carry-forward. Every input is sliced with an explicit `< t` before the
target is read.

Also checks the whole cohort for G1's image frames (SDO 6-hourly, LASCO 2-hourly): their observation time against t.

Quiet issue rule (inputs only): test split, not triggered, issued at 03 UT, all eight hourly OMNI channels valid in all
96 hours (slot rule), all 96 C2 slots own; the earliest such issue.

    source ~/.research_env && python scripts/g2_gate_e.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g2_gate_c import load_catalog, with_prev  # noqa: E402
from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.frames import cache_path, lasco_running_difference, load_frame  # noqa: E402
from geoindex_daily.storm import image_slot_times  # noqa: E402

H = pd.Timedelta(hours=1)
PDYN_K = 1.6726e-6
OMNI = {"vsw": "bulk_speed", "np": "proton_density", "tp": "ion_temperature", "by": "by_gsm", "bz": "bz_gsm", "bt": "bt"}
G2 = ["vsw", "np", "tp", "by", "bz", "bt", "bz_min", "pdyn"]
SDO = ("aia193", "aia211", "hmi_m45")
PACK = Path.home() / "Projects" / "GeoIndex" / "remote-packs" / "lead1-w41"


def hourly_sw(minutes: pd.DataFrame, t: pd.Timestamp):
    """96 x 8 values, masks (slot rule, minute rule), slot starts and the last minute tag used; minutes < t only."""
    m = minutes[(minutes.index >= t - 96 * H) & (minutes.index < t)]
    assert m.index.max() < t
    grid = pd.date_range(t - 96 * H, t, freq="min", inclusive="left")
    m = m.reindex(grid)
    A = {k: m[c].to_numpy("float64").reshape(96, 60) for k, c in OMNI.items()}
    pair = ~np.isnan(A["np"]) & ~np.isnan(A["vsw"])
    with np.errstate(all="ignore"):
        val = {k: np.nanmean(A[k], 1) for k in OMNI}
        val["bz_min"] = np.nanmin(A["bz"], 1)
        val["pdyn"] = np.nanmean(np.where(pair, PDYN_K * A["np"] * A["vsw"] ** 2, np.nan), 1)
    valid = {k: ~np.isnan(A[k]) for k in OMNI}
    valid["bz_min"], valid["pdyn"] = valid["bz"], pair
    slot = np.stack([valid[k].reshape(96, 12, 5).any(2).sum(1) >= 8 for k in G2], 1)
    minute = np.stack([valid[k].sum(1) >= 36 for k in G2], 1)
    X = np.stack([val[k] for k in G2], 1).astype(np.float32)
    any_valid = np.stack([valid[k].any(1) for k in G2], 1)
    last_tag = grid[np.flatnonzero(np.stack(list(valid.values())).any(0).ravel())[-1]] if any_valid.any() else None
    return X, slot, minute, pd.date_range(t - 96 * H, periods=96, freq="h"), last_tag


def main() -> int:
    data = default_data_dir()
    out = data / "storm3h" / "g2_data_preflight_20261208"
    root = Path(os.environ["RESEARCH_ARCHIVE_ROOT"])
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    checks, timeline = [], []

    def check(issue, name, ok, detail=""):
        checks.append({"issue": issue, "check": name, "result": "PASS" if ok else "FAIL", "detail": str(detail)})

    man = pd.read_parquet(data / "storm_trigger" / "storm3h_issue_times.parquet")
    man = man[man.use_24].set_index("issue_time")
    sel = pd.read_csv(data / "storm3h" / "event_profiles_w49" / "01_selected_events.csv", parse_dates=["t0"])
    b5 = pd.read_csv(out / "05b_issue_hourly_sw_coverage.csv")
    c5 = pd.read_csv(out / "05c_issue_lasco_hourly_coverage.csv")
    q = b5.merge(c5[["issue_id", "qcclean_own_of_96"]], on="issue_id")
    q["t"] = pd.to_datetime(q.issue_id.str[:16])
    q = q[(q.split == "test") & ~q.triggered & (q.t.dt.hour == 3) & (q.g2_slot60_frac_all8 == 1) & (q.qcclean_own_of_96 == 96)]
    quiet = q.t.min()
    issues = [(e.st_id, e.t0, int(e.episode)) for e in sel[sel.st_id.isin(["ST01", "ST02", "ST03"])].itertuples()]
    issues.append(("QUIET", quiet, None))

    minutes = pd.read_parquet(Path.home() / "Projects" / "GeoIndex" / "datasets" / "cache" / "omni_1min_20100101_20260101.parquet",
                              columns=["time"] + list(OMNI.values())).set_index("time")
    feat = pd.read_parquet(data / "storm_trigger" / "storm3h_features.parquet")
    cat = load_catalog()
    full = (cat.r1col == 20) & (cat.r2col == 1043) & (cat.r1row == 1) & (cat.r2row == 1024)
    qcc = cat[(cat["filter"] == "Orange") & (cat.naxis1 == 1024) & (cat.naxis2 == 1024) & (cat.polar == "Clear")
              & cat.lp_num.isin(["Normal", "Seq PW"]) & full & (cat.datazer.fillna(0) <= 0.1 * 1024 * 1024)
              & ~cat.t.duplicated(keep=False)].reset_index(drop=True)
    ct = qcc.t.to_numpy()
    pj, pok = with_prev(ct)
    scale = json.loads((data / "frames1024" / "calibration.json").read_text())["lasco_c2_rd"]["scale"]   # G1 calibration of record (the pack has none)
    sdo_tab = pd.read_parquet(PACK / "slot_table.parquet")
    sdo_tab["slot_time"] = sdo_tab.date + pd.to_timedelta(sdo_tab.slot_hour, unit="h")
    sdo_tab = sdo_tab.set_index(["source", "slot_time"]).datetime
    summary = {}

    for name, t, ep in issues:
        t = pd.Timestamp(t)
        iid = t.strftime("%Y-%m-%dT%H:%MZ")
        # ---- solar wind ----------------------------------------------------------------------------------
        X, m_slot, m_min, sw_slots, last_tag = hourly_sw(minutes, t)
        check(name, "SW hourly shape 96 x 8 + masks 96 x 8", X.shape == (96, 8) and m_slot.shape == (96, 8), X.shape)
        check(name, "SW last minute tag < t (minute interval ends <= t)", last_tag is not None and last_tag < t,
              f"last tag {last_tag}, ends {last_tag + pd.Timedelta(minutes=1) if last_tag is not None else None}")
        check(name, "SW last hourly slot ends at t", sw_slots[-1] + H == t, sw_slots[-1])
        for i, s in enumerate(sw_slots):
            timeline.append({"issue": name, "stream": "omni_hourly", "slot": i, "slot_start": s, "slot_end": s + H,
                             "obs_time": None, "status": "valid8" if m_slot[i].all() else f"masked {int((~m_slot[i]).sum())}"})
        # ---- ap / X-ray (3 h) ------------------------------------------------------------------------------
        past = feat[feat.index < t]                                        # bins starting before t
        x3 = past[["xray_mean_log", "xray_max_log"]].ffill(limit=24)
        h3 = past.index[-32:]
        T3 = np.stack([past.ap.loc[h3], x3.xray_mean_log.loc[h3], x3.xray_max_log.loc[h3]], 1)
        check(name, "ap / X-ray shape 32 x 3, complete", T3.shape == (32, 3) and np.isfinite(T3).all(), T3.shape)
        check(name, "3-hour bins: first starts t-96h, last ends at t", h3[0] == t - 96 * H and h3[-1] + 3 * H == t,
              f"{h3[0]} .. {h3[-1] + 3 * H}")
        trig = float(past.ap.iloc[-1])
        check(name, "trigger = ap of the completed bin [t-3h, t), equals manifest", np.isclose(trig, man.at[t, "trigger_ap"]),
              f"bin {past.index[-1]}..{t}: {trig}")
        if ep is not None:
            check(name, "issue and episode equal the frozen manifest and W50 anchor",
                  t in man.index and man.at[t, "episode"] == ep and bool(man.at[t, "triggered"]), f"episode {ep}")
        else:
            check(name, "quiet issue in cohort, not triggered", t in man.index and not man.at[t, "triggered"],
                  f"trigger ap {man.at[t, 'trigger_ap']}")
        # ---- C2 hourly ------------------------------------------------------------------------------------
        c2 = np.full((96, 1024, 1024), 127, np.uint8)
        c2_mask = np.zeros(96, bool)
        obs = []
        for i in range(96):
            s = t - (96 - i) * H
            k = np.searchsorted(ct, (s + H).to_datetime64(), side="left") - 1
            while k >= 0 and ct[k] >= s.to_datetime64() and not pok[k]:
                k -= 1
            if k >= 0 and ct[k] >= s.to_datetime64():
                cur, prv = qcc.iloc[k], qcc.iloc[pj[k]]
                cd, chh = load_frame(root / cur.file_path)
                pd_, ph = load_frame(root / prv.file_path)
                c2[i] = lasco_running_difference(cd, chh["EXPTIME"], pd_, ph["EXPTIME"], scale)
                c2_mask[i] = True
                end = cur.t + pd.Timedelta(seconds=float(cur.exptime))
                obs.append(end)
                timeline.append({"issue": name, "stream": "c2_rd_hourly", "slot": i, "slot_start": s, "slot_end": s + H,
                                 "obs_time": cur.t, "obs_end": end, "ref_time": prv.t,
                                 "ref_gap_min": round((cur.t - prv.t).total_seconds() / 60, 2),
                                 "age_at_slot_end_min": round((s + H - cur.t).total_seconds() / 60, 2), "status": "own"})
            else:
                timeline.append({"issue": name, "stream": "c2_rd_hourly", "slot": i, "slot_start": s, "slot_end": s + H,
                                 "status": "missing (no fill: mask 0, neutral 127)"})
        tl = pd.DataFrame([r for r in timeline if r["issue"] == name and r["stream"] == "c2_rd_hourly" and r["status"] == "own"])
        check(name, "C2 shape 96 x 1024 x 1024 + mask 96", c2.shape == (96, 1024, 1024), f"own {int(c2_mask.sum())} of 96")
        check(name, "C2 exposure end < its slot end <= t; reference before frame",
              bool(((tl.obs_end < tl.slot_end) & (tl.slot_end <= t) & (tl.ref_time < tl.obs_time)).all()) if len(tl) else True,
              f"latest exposure end {max(obs) if obs else None}")
        # ---- SDO (G1 cache) -------------------------------------------------------------------------------
        slots = image_slot_times(t, 16, 6)
        sdo = np.empty((3, 16, 1024, 1024), np.uint8)
        sdo_obs = []
        for c, ch in enumerate(SDO):
            for f, s in enumerate(slots):
                sdo[c, f] = np.load(cache_path(PACK / "frames1024", ch, s))
                ot = sdo_tab.get((ch, s))
                sdo_obs.append(ot)
                timeline.append({"issue": name, "stream": ch, "slot": f, "slot_start": s, "obs_time": ot,
                                 "obs_minus_slot_min": round((ot - s).total_seconds() / 60, 2), "status": "G1 cache"})
        check(name, "SDO shape 3 x 16 x 1024 x 1024", sdo.shape == (3, 16, 1024, 1024))
        check(name, "SDO frame observation time < t", max(sdo_obs) < t, f"latest {max(sdo_obs)}; slots {slots[0]}..{slots[-1]}")
        # ---- target, read only now ------------------------------------------------------------------------
        fut = feat[feat.index >= t].ap.iloc[:8]
        check(name, "target 8 bins, first starts exactly at t", len(fut) == 8 and fut.index[0] == t and fut.notna().all(),
              f"{fut.index[0]} .. {fut.index[-1] + 3 * H}")
        all_obs = [last_tag] + obs + sdo_obs + [h3[-1]]
        check(name, "max(input observation time) < t (interval ends <= t)", max(all_obs) < t, max(all_obs))
        summary[name] = {"issue": iid, "episode": ep, "sw_slot_rule_valid_frac": round(float(m_slot.mean()), 4),
                         "sw_minute_rule_valid_frac": round(float(m_min.mean()), 4), "c2_own": int(c2_mask.sum()),
                         "shapes": {"sw": list(X.shape), "sw_mask": list(m_slot.shape), "ts3h": list(T3.shape),
                                    "c2": list(c2.shape), "c2_mask": [96], "sdo": list(sdo.shape), "target": [len(fut)]},
                         "last_sw_hour": {k: (None if np.isnan(X[-1, j]) else round(float(X[-1, j]), 2)) for j, k in enumerate(G2)},
                         "target_ap": fut.round().astype(int).tolist()}

        # ---- preview ---------------------------------------------------------------------------------------
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(15, 8))
        own_i = np.flatnonzero(c2_mask)[-6:]
        for j, i in enumerate(own_i):
            ax = fig.add_subplot(3, 6, j + 1)
            ax.imshow(c2[i, ::4, ::4], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"C2 RD slot {i}\n{(t - (96 - i) * H):%m-%d %H}-{(t - (95 - i) * H):%H} UT", fontsize=7)
            ax.axis("off")
        for c, ch in enumerate(SDO):
            ax = fig.add_subplot(3, 6, 7 + c)
            ax.imshow(sdo[c, -1, ::4, ::4], cmap="gray")
            ax.set_title(f"{ch} slot {slots[-1]:%m-%d %H}", fontsize=7)
            ax.axis("off")
        ax = fig.add_subplot(3, 2, 5)
        for j, k in enumerate(("bz", "bz_min")):
            ax.step(sw_slots, X[:, G2.index(k)], where="post", label=k)
        ax.axvline(t, c="r")
        ax.set_title("hourly Bz mean / min (nT), inputs end at t (red)", fontsize=8)
        ax.legend(fontsize=7)
        ax = fig.add_subplot(3, 2, 6)
        ax.step(h3, T3[:, 0], where="post", label="ap input (32 bins)")
        ax.step(fut.index, fut.to_numpy(), where="post", c="0.5", ls="--", label="target (not an input)")
        ax.axvline(t, c="r")
        ax.legend(fontsize=7)
        fig.suptitle(f"Gate E smoke test {name}, issue {iid} (inspection only)")
        fig.tight_layout()
        fig.savefig(figs / f"gate_e_{name}.png", dpi=110)
        plt.close(fig)
        del c2, sdo

    # ---- cohort-wide: G1 image frames against t ------------------------------------------------------------
    t_all = pd.DatetimeIndex(man.index)
    worst = {}
    for ch in SDO:
        last = (t_all - pd.Timedelta(1, "us")).floor("6h")
        ot = pd.DatetimeIndex(sdo_tab.reindex(pd.MultiIndex.from_arrays([[ch] * len(last), last])).to_numpy())
        d = (ot - t_all) / pd.Timedelta(minutes=1)
        worst[ch] = {"max_obs_minus_t_min": float(np.nanmax(d)), "frames_at_or_after_t": int((d >= 0).sum()),
                     "frames_within_10min_before_t": int(((d < 0) & (d >= -10)).sum())}
    l12 = pd.read_parquet(data / "slot_table_lasco12.parquet").dropna(subset=["file_path"])
    l12["slot_time"] = l12.date + pd.to_timedelta(l12.slot_hour, unit="h")
    fill = pd.read_parquet(data / "storm_trigger" / "storm3h_lasco_fill.parquet").set_index("slot_time")
    last = (t_all - pd.Timedelta(1, "us")).floor("2h")
    src = fill.source_slot.reindex(last)
    ot = pd.DatetimeIndex(l12.set_index("slot_time").datetime.reindex(src.to_numpy()).to_numpy())
    d = (ot - t_all) / pd.Timedelta(minutes=1)
    worst["lasco_c2_rd_2h_g1"] = {"max_obs_minus_t_min": float(np.nanmax(d)), "frames_at_or_after_t": int((d >= 0).sum()),
                                  "frames_within_10min_before_t": int(((d < 0) & (d >= -10)).sum())}
    for k, v in worst.items():
        check("COHORT", f"G1 {k}: last-slot frame observation time < t (all {len(t_all)} issues)",
              v["frames_at_or_after_t"] == 0, v)

    ck = pd.DataFrame(checks)
    ck.to_csv(out / "gate_e_checks.csv", index=False)
    pd.DataFrame(timeline).to_csv(out / "gate_e_timeline.csv", index=False)
    (out / "gate_e_summary.json").write_text(json.dumps({"quiet_issue": str(quiet), "issues": summary, "g1_frames_vs_t": worst},
                                                        indent=1, default=str))
    pd.set_option("display.width", 250, "display.max_colwidth", 160)
    print(ck.to_string(index=False))
    print(json.dumps(worst, indent=1))
    return 0 if (ck.result == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
