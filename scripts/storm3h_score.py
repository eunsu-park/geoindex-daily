"""Score the storm-triggered pilot (scripts/storm3h_train.py runs): seed ensembles, paired differences, lead bins.

Reads <dir>/<tag>_preds_A_*_sel<sel>_L4_s{0,1,2}.npz from the given folders. Per model: the three seeds and their
ensemble (mean of the seeds' point forecasts, expm1(mu) capped at ap = 400, the rule fixed on 2026-12-05) on the test set, 3-hour MAE and CC over the triggered origins
(and over all origins for the all-origin models), per lead bin, and the mean 68 / 95 % coverage of the seeds.
Persistence (every target bin = the trigger bin's ap) is the reference on the same origins. Paired differences of the
ensembles on the triggered origins come with a 95 % interval from a bootstrap over storm episodes (origins of one
episode stay together) and with the seed spread δ = 2 · pooled seed SD · sqrt(2 / 3) of the single-seed MAEs.

    python scripts/storm3h_score.py ~/Projects/GeoIndex/daily/storm3h/pilot-g0 ~/Projects/GeoIndex/daily/storm3h/pilot-g1

Writes 04_paired_metrics_by_horizon.csv (models) and 04b_paired_differences.csv to --out (default: the parent of the
first folder).
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.storm import AP_MAX  # noqa: E402

MODELS = [("G0", "g0", "all"), ("G0 (storm-selected)", "g0", "storm"), ("S0", "s0", "storm"), ("S1", "s1", "storm"),
          ("G1", "g1", "all"), ("G1 (storm-selected)", "g1", "storm"), ("S2", "s2", "storm"), ("S3", "s3", "storm")]
PAIRS = [("G0", "S0"), ("G0", "G1"), ("G1", "S2"), ("S0", "S2"), ("G0", "S1"), ("G1", "S3"),
         ("G0", "G0 (storm-selected)"), ("G1", "G1 (storm-selected)"), ("persistence", "G0")]


def load(dirs, tag, sel, part="test"):
    seeds = []
    for s in (0, 1, 2):
        f = [p for d in dirs for p in glob.glob(f"{d}/{tag}_preds_A_*_sel{sel}_L4_s{s}.npz")]
        assert len(f) == 1, (tag, sel, s, f)
        z = np.load(f[0])
        seeds.append({k: z[f"{k}_{part}"] for k in ("t", "trig", "y", "mu", "sigma")})
    assert all((s["t"] == seeds[0]["t"]).all() for s in seeds)
    return seeds


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", default=None)
    p.add_argument("--boot", type=int, default=5000)
    args = p.parse_args()
    out = Path(args.out) if args.out else Path(args.dirs[0]).parent
    it = pd.read_parquet(default_data_dir() / "storm_trigger" / "storm3h_issue_times.parquet").set_index("issue_time")

    rows, err, cohort = [], {}, None
    for name, tag, sel in MODELS:
        seeds = load(args.dirs, tag, sel)
        g = seeds[0]["trig"]
        t, y = seeds[0]["t"][g], seeds[0]["y"][g]
        if cohort is None:
            cohort = t
            trig_ap = it.trigger_ap.reindex(pd.DatetimeIndex(t)).to_numpy()
            err["persistence"] = np.abs(trig_ap[:, None] - y)
            rows.append({"model": "persistence", "n_triggered": len(t), "storm_mae_3h": err["persistence"].mean(),
                         "storm_cc_3h": np.corrcoef(np.repeat(trig_ap, y.shape[1]), y.ravel())[0, 1],
                         **{f"storm_mae_bin{h + 1}": err["persistence"][:, h].mean() for h in range(y.shape[1])}})
        assert (t == cohort).all(), f"{name}: another triggered cohort"
        raw = np.stack([np.expm1(s["mu"][g]) for s in seeds])
        ps = np.minimum(raw, AP_MAX)
        ens = ps.mean(0)
        err[name] = np.abs(ens - y)
        single = np.abs(ps - y).mean(axis=(1, 2))
        ly = np.log1p(y)
        row = {"model": name, "n_triggered": len(t), "storm_mae_3h": err[name].mean(),
               "storm_cc_3h": np.corrcoef(ens.ravel(), y.ravel())[0, 1],
               "storm_mae_seed_mean": single.mean(), "storm_mae_seed_sd": single.std(ddof=1),
               "storm_mae_seeds": " / ".join(f"{v:.2f}" for v in single),
               "storm_bias": (ens - y).mean(), "storm_mae_3h_uncapped": np.abs(raw.mean(0) - y).mean(),
               "n_forecasts_above_cap": int((raw > AP_MAX).sum()),
               "storm_cover68": np.mean([(np.abs(ly - s["mu"][g]) <= s["sigma"][g]).mean() for s in seeds]),
               "storm_cover95": np.mean([(np.abs(ly - s["mu"][g]) <= 1.96 * s["sigma"][g]).mean() for s in seeds]),
               **{f"storm_mae_bin{h + 1}": err[name][:, h].mean() for h in range(y.shape[1])}}
        if tag in ("g0", "g1"):
            ya = seeds[0]["y"]
            ea = np.minimum(np.stack([np.expm1(s["mu"]) for s in seeds]), AP_MAX).mean(0)
            row.update({"n_all": len(ya), "all_mae_3h": np.abs(ea - ya).mean(), "all_cc_3h": np.corrcoef(ea.ravel(), ya.ravel())[0, 1]})
        row["_single"] = single
        rows.append(row)
    res = pd.DataFrame(rows)
    single = {r["model"]: r["_single"] for r in rows if "_single" in r}
    res.drop(columns="_single").to_csv(out / "04_paired_metrics_by_horizon.csv", index=False, float_format="%.3f")

    ep = it.episode.reindex(pd.DatetimeIndex(cohort)).to_numpy()
    ids = np.unique(ep)
    members = [np.flatnonzero(ep == e) for e in ids]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(args.boot)]
    diffs = []
    for a, b in PAIRS:
        d = err[b].mean(1) - err[a].mean(1)                       # per origin, b − a (negative: b better)
        boot = np.array([d[i].mean() for i in draws])
        row = {"comparison": f"{b} − {a}", "n_origins": len(d), "n_episodes": len(ids), "diff_storm_mae_3h": d.mean(),
               "ci95_lo": np.percentile(boot, 2.5), "ci95_hi": np.percentile(boot, 97.5)}
        if a in single and b in single:
            sp = np.sqrt((single[a].var(ddof=1) + single[b].var(ddof=1)) / 2)
            row["seed_delta"] = 2 * sp * np.sqrt(2 / 3)
        for h in range(err[a].shape[1]):
            row[f"diff_bin{h + 1}"] = (err[b][:, h] - err[a][:, h]).mean()
        diffs.append(row)
    dd = pd.DataFrame(diffs)
    dd.to_csv(out / "04b_paired_differences.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(res.drop(columns=["_single"] + [c for c in res if "bin" in c]).round(3).to_string(index=False))
    print(res[["model"] + [c for c in res if "bin" in c]].round(1).to_string(index=False))
    print(dd[[c for c in dd if "bin" not in c]].round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
