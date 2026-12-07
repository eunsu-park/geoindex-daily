"""Storm-event forecast profiles of the storm-triggered pilot (co-author work order of 2026-12-06, revision 2).

Ten storm episodes of test split A, each at its first triggered issue t0 (never moved): observed 3-hourly ap against the
three-seed ensembles of G0, S0, G1 and S2 (point forecast = mean of the seeds' expm1(mu), each capped at ap = 400), the
68 / 95 % intervals and P(ap >= 48) of the three-seed mixture, and the 3-hour solar wind bins the models read.

Selection (by observation, never by model performance): six anchors given by their W47 shock times, the two HSS
episodes with the highest peak (second one from another year when the peak ties), episode-de-duplicated mixed
episodes: the highest peak not yet selected and the highest-peak 2022 one. Ties: earliest first trigger.

    python scripts/storm3h_event_profiles.py ~/Projects/GeoIndex/daily/storm3h/pilot-g0 ~/Projects/GeoIndex/daily/storm3h/pilot-g1

Writes to --out (default <parent of the first folder>/event_profiles_w49): 01_selected_events.csv,
02_event_metrics.csv, 03_all_episode_summary.csv, 03b_episode_peak_eligibility.csv, 03c_cohort_paired_differences.csv,
04_cap_audit.csv, 05_probability_metrics.csv, event_ST01..10 and audit / montage / lead-time / delta figures (png + pdf).
Needs the read-only database (source ~/.research_env) for the DONKI shock and high-speed-stream times.
"""
import argparse
import sys
from math import erf
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.db import connect  # noqa: E402
from geoindex_daily.storm import AP_MAX, BIN, THRESHOLD, load_donki_drivers  # noqa: E402
from storm3h_score import load  # noqa: E402

MODELS = {"G0": ("g0", "all"), "S0": ("s0", "storm"), "G1": ("g1", "all"), "S2": ("s2", "storm")}
STYLE = {"G0": ("#257de0", "-"), "S0": ("#257de0", "--"), "G1": ("#f47230", "-"), "S2": ("#f47230", "--")}
LABEL = {"G0": "G0  all issues", "S0": "S0  G0 fine-tuned on storms", "G1": "G1  all issues + solar wind",
         "S2": "S2  G1 fine-tuned on storms"}
PAIRS = [("G0", "S0"), ("G0", "G1"), ("G1", "S2"), ("G0", "S2")]
ANCHORS = [("ST01", "E01", "2024-05-10 16:36"), ("ST02", "E02", "2024-10-10 14:46"), ("ST03", "E04", "2024-03-24 14:10"),
           ("ST04", "E03", "2025-11-11 22:11"), ("ST05", "E07", "2025-06-01 05:22"), ("ST06", "E08", "2025-08-08 23:46")]
AUDIT_ISSUE = "2024-05-11 03:00"                             # the issue whose uncapped G1 forecast reached 5,258
H = 8
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
L48 = np.log1p(THRESHOLD)


def mixture(mu, sigma):
    """68 / 95 % interval bounds and P(ap >= 48) of the equal-weight mixture of the seeds' Gaussians in log1p ap.

    mu, sigma: (seeds, ..., H). Bounds are mapped to ap with expm1 and capped at AP_MAX (a monotone map, so the
    capped bound is the quantile of the capped variable).
    """
    grid = np.linspace(-1.0, 12.0, 1301)
    z = (grid[:, None, None, None] - mu[None]) / (sigma[None] * np.sqrt(2))
    cdf = (0.5 * (1 + np.vectorize(erf)(z))).mean(1)                     # (grid, ..., H)
    out = {}
    for name, q in (("lo95", 0.025), ("lo68", 0.16), ("hi68", 0.84), ("hi95", 0.975)):
        idx = np.clip((cdf < q).sum(0), 1, len(grid) - 1)
        out[name] = np.clip(np.expm1(grid[idx]), 0, AP_MAX)
    z48 = (L48 - mu) / (sigma * np.sqrt(2))
    out["p48"] = (0.5 * (1 - np.vectorize(erf)(z48))).mean(0)
    return out


def metrics(y, ens, raw, ps, t0):
    """Scores of one issue for one model: y (H,), ens (H,) capped ensemble, raw / ps (seeds, H) uncapped / capped."""
    e = ens - y
    seed_mae = np.abs(ps - y).mean(1)
    return {"MAE_0_9h": np.abs(e[:3]).mean(), "MAE_9_24h": np.abs(e[3:]).mean(), "MAE_0_24h": np.abs(e).mean(),
            "mean_error_0_24h": e.mean(), "observed_target_peak_ap": y.max(), "predicted_target_peak_ap": ens.max(),
            "target_window_peak_error": ens.max() - y.max(),
            "target_window_peak_timing_error_h": 3.0 * (int(ens.argmax()) - int(y.argmax())),   # first maximum in time
            "obs_above48_bins": int((y >= THRESHOLD).sum()), "pred_above48_bins": int((ens >= THRESHOLD).sum()),
            "seed_mae_min": seed_mae.min(), "seed_mae_max": seed_mae.max(),
            "seed_peak_min": ps.max(1).min(), "seed_peak_max": ps.max(1).max(),
            "cap_flag": bool((raw > AP_MAX).any()), "n_above_cap": int((raw > AP_MAX).sum()), "max_uncapped": raw.max()}


def select(ep):
    """The ten episodes. ep: test episodes with a triggered issue (columns episode, start, end, peak_ap, driver, t0)."""
    rows, used = [], set()
    for st, w47, shock in ANCHORS:
        s = pd.Timestamp(shock)
        hit = ep[(ep.start - pd.Timedelta(hours=48) <= s) & (s <= ep.end)]
        hit = hit.iloc[(hit.start - s).abs().argsort()[:1]]
        assert len(hit) == 1, (st, shock)
        rows.append((st, w47, int(hit.episode.iloc[0]), s, "anchor of the work order (W47 event)"))
        used.add(rows[-1][2])
    rank = ep.sort_values(["peak_ap", "t0"], ascending=[False, True])
    hss = rank[(rank.driver == "HSS") & ~rank.episode.isin(used)]
    first = hss.iloc[0]
    tied = hss.iloc[1:][hss.iloc[1:].peak_ap == hss.iloc[1].peak_ap]
    other = tied[tied.t0.dt.year != first.t0.year]
    second = (other if len(other) else tied).iloc[0]
    rows.append(("ST07", "", int(first.episode), None, "HSS episode with the highest peak"))
    rows.append(("ST08", "", int(second.episode), None, "next HSS episode by peak; among equal peaks the earliest from another year"))
    used |= {rows[-1][2], rows[-2][2]}
    mixed = rank[(rank.driver == "mixed") & ~rank.episode.isin(used)]
    rows.append(("ST09", "", int(mixed.iloc[0].episode), None, "mixed episode with the highest peak not already selected"))
    used.add(rows[-1][2])
    m22 = mixed[(mixed.t0.dt.year == 2022) & ~mixed.episode.isin(used)]
    rows.append(("ST10", "", int(m22.iloc[0].episode), None, "2022 mixed episode with the highest peak (tie: earliest first trigger)"))
    assert len({r[2] for r in rows}) == 10
    return rows


def stairs(ax, t_start, values, **kw):
    edges = mdates.date2num(pd.DatetimeIndex([*t_start, t_start[-1] + BIN]).to_pydatetime())
    return ax.stairs(values, edges, baseline=None, **kw)


def style_axis(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def mark_issue(ax, t0, short=True, label=False):
    ax.axvline(t0, color=INK, lw=1.0)
    if short:
        ax.axvspan(t0, t0 + 3 * BIN, color="#000000", alpha=0.06, lw=0)
    ax.axvspan(t0, t0 + H * BIN, color="#000000", alpha=0.03, lw=0)
    if label:
        ax.annotate("issue t0", (t0, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10), textcoords="offset points",
                    fontsize=8, color=INK)


def forecast_panel(ax, f3, t0, ens, compact=False):
    lo, hi = t0 - pd.Timedelta(hours=24), t0 + pd.Timedelta(hours=48 if not compact else 24)
    obs = f3.ap[(f3.index >= lo) & (f3.index < hi)]
    stairs(ax, obs.index, obs.to_numpy(), color=INK, lw=1.8, label="observed ap")
    tt = t0 + BIN * np.arange(H)
    for m, v in ens.items():
        stairs(ax, tt, v, color=STYLE[m][0], ls=STYLE[m][1], lw=1.6 if not compact else 1.2, label=LABEL[m] if not compact else m)
    ax.axhline(THRESHOLD, color=MUTED, lw=0.8, ls=":")
    mark_issue(ax, t0, label=not compact)
    top = max(float(obs.max()), max(float(v.max()) for v in ens.values()))
    ax.set_ylim(0, min(AP_MAX, top) * 1.12 + 5)
    ax.set_xlim(lo, hi)


def event_figure(path, title, caption, f3, t0, ens, mix, y, arrivals):
    fig, axes = plt.subplots(6, 1, figsize=(10.5, 13.2), sharex=True, gridspec_kw={"height_ratios": [1, 1, 3.2, 1.5, 1.5, 1.1]})
    lo, hi = t0 - pd.Timedelta(hours=24), t0 + pd.Timedelta(hours=48)
    ctx = f3[(f3.index >= lo) & (f3.index < hi)]
    for ax, col, lab in ((axes[0], "vsw", "Vsw [km/s]"), (axes[1], "bz_gsm", "Bz GSM [nT]")):
        stairs(ax, ctx.index, ctx[col].where(ctx[f"m_{col}"] == 1).to_numpy(), color=INK, lw=1.3)
        ax.axvline(t0, color=INK, lw=1.0)
        ax.axvspan(t0, hi, color="#000000", alpha=0.06, lw=0)
        style_axis(ax, lab)
    axes[1].axhline(0, color=MUTED, lw=0.8, ls=":")
    axes[0].annotate("after t0: observed context, not available to the models", (t0, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(4, -10), textcoords="offset points", fontsize=8, color=MUTED)
    forecast_panel(axes[2], f3, t0, ens)
    style_axis(axes[2], "ap (3-hourly)")
    axes[2].legend(loc="upper left", fontsize=8, frameon=False, ncol=1)
    axes[2].annotate("ap = 48", (hi, THRESHOLD), xytext=(-3, 2), textcoords="offset points", fontsize=8, color=MUTED, ha="right")
    tt = t0 + BIN * np.arange(H)
    obs = ctx.ap
    for ax, m in ((axes[3], "G0"), (axes[4], "G1")):
        c = STYLE[m][0]
        edges = mdates.date2num(pd.DatetimeIndex([*tt, tt[-1] + BIN]).to_pydatetime())
        ax.stairs(mix[m]["hi95"], edges, baseline=mix[m]["lo95"], fill=True, color=c, alpha=0.18, lw=0, label="95 % interval")
        ax.stairs(mix[m]["hi68"], edges, baseline=mix[m]["lo68"], fill=True, color=c, alpha=0.38, lw=0, label="68 % interval")
        stairs(ax, obs.index, obs.to_numpy(), color=INK, lw=1.4, label="observed ap")
        ax.axhline(THRESHOLD, color=MUTED, lw=0.8, ls=":")
        mark_issue(ax, t0, short=False)
        ax.set_ylim(0, min(AP_MAX, max(float(obs.max()), float(mix[m]["hi95"].max()))) * 1.1 + 5)
        style_axis(ax, f"ap, {m}")
        ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=1, title=f"{m}: three-seed mixture", title_fontsize=8, alignment="left")
    for m in ("G0", "G1"):
        stairs(axes[5], tt, mix[m]["p48"], color=STYLE[m][0], lw=1.6, label=m)
    stairs(axes[5], tt, (y >= THRESHOLD).astype(float), color=INK, lw=1.0, ls=":", label="observed ap ≥ 48 (1 = yes)")
    mark_issue(axes[5], t0, short=False)
    axes[5].set_ylim(-0.05, 1.05)
    style_axis(axes[5], "P(ap ≥ 48) per bin")
    axes[5].legend(loc="upper left", fontsize=8, frameon=False, ncol=1)
    for k, (when, text) in enumerate([a for a in arrivals if lo <= a[0] <= hi]):
        for ax in axes[:3]:
            ax.axvline(when, color="#8a8a8a", lw=1.0, ls="--")
        axes[2].annotate(text, (when, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -22 - 11 * (k % 3)), textcoords="offset points",
                         fontsize=7.5, color=MUTED)
    axes[5].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H UT"))
    axes[5].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    fig.suptitle(title, x=0.07, ha="left", fontsize=12, color=INK, y=0.992)
    fig.text(0.07, 0.008, caption, fontsize=8, color=INK, family="monospace", va="bottom")
    fig.tight_layout(rect=(0, 0.085, 1, 0.975))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", default=None)
    p.add_argument("--boot", type=int, default=5000)
    args = p.parse_args()
    out = Path(args.out) if args.out else Path(args.dirs[0]).parent / "event_profiles_w49"
    out.mkdir(parents=True, exist_ok=True)
    data = default_data_dir() / "storm_trigger"
    it = pd.read_parquet(data / "storm3h_issue_times.parquet").set_index("issue_time")
    f3 = pd.read_parquet(data / "storm3h_features.parquet")
    ep_all = pd.read_csv(data / "03b_episode_drivers.csv", parse_dates=["start", "end"])
    with connect("swpy_data", timeout=30) as conn:
        shocks, hss = load_donki_drivers(conn)

    # predictions on the common triggered cohort
    pred, t, y = {}, None, None
    for m, (tag, sel) in MODELS.items():
        seeds = load(args.dirs, tag, sel)
        g = seeds[0]["trig"]
        if t is None:
            t, y = pd.DatetimeIndex(seeds[0]["t"][g]), seeds[0]["y"][g]
        assert (pd.DatetimeIndex(seeds[0]["t"][g]) == t).all(), f"{m}: another triggered cohort"
        mu, sg = np.stack([s["mu"][g] for s in seeds]), np.stack([s["sigma"][g] for s in seeds])
        raw = np.expm1(mu)
        pred[m] = {"mu": mu, "sigma": sg, "raw": raw, "ps": np.minimum(raw, AP_MAX), "ens": np.minimum(raw, AP_MAX).mean(0)}
        pred[m]["mix"] = mixture(mu, sg)
    assert np.allclose(y, np.stack([f3.ap.reindex(t + BIN * h).to_numpy() for h in range(H)], 1)), "targets are not the bins from t"
    episode = it.episode.reindex(t).to_numpy()
    pos = {ti: i for i, ti in enumerate(t)}

    # episodes of the test cohort and their first issue
    first = pd.Series(t, index=episode).groupby(level=0).min()
    ep = ep_all[ep_all.episode.isin(first.index)].copy()
    ep["t0"] = ep.episode.map(first)
    ep["n_triggered_issues"] = ep.episode.map(pd.Series(episode).value_counts())
    ep["trigger_ap"] = it.trigger_ap.reindex(ep.t0).to_numpy()

    def arrivals_of(row, anchor=None):
        lo, hi = row.start - pd.Timedelta(hours=48), row.end + pd.Timedelta(hours=24)
        out_ = [(s, "shock (DONKI)") for s in shocks[(shocks >= lo) & (shocks <= hi)]]
        out_ += [(s, "HSS (DONKI)") for s in hss[(hss >= lo) & (hss <= hi)]]
        if anchor is not None and not any(abs(s - anchor) < pd.Timedelta(minutes=30) for s, _ in out_):
            out_.append((anchor, "shock (W47)"))
        return sorted(out_)

    # peak eligibility of every episode at its first issue
    elig = []
    for r in ep.itertuples():
        bins = f3.ap[(f3.index >= r.start) & (f3.index < r.end)]
        peak_t = bins.index[bins.to_numpy() == bins.max()]
        yy = y[pos[r.t0]]
        elig.append({"episode": r.episode, "driver": r.driver, "t0": r.t0, "trigger_ap": r.trigger_ap, "episode_peak_ap": bins.max(),
                     "first_peak_time": peak_t[0], "global_peak_before_issue": bool(peak_t[0] < r.t0),
                     "global_peak_future_in_24h": bool(((peak_t >= r.t0) & (peak_t < r.t0 + H * BIN)).any()),
                     "global_peak_after_24h": bool((peak_t >= r.t0 + H * BIN).any()),
                     "target_has_ap_ge48": bool((yy >= THRESHOLD).any()), "observed_target_peak_ap": yy.max()})
    elig = pd.DataFrame(elig)
    # one class per episode; the episode maximum can occur in several bins, so the three flags above overlap
    elig["peak_class_at_first_issue"] = np.where(elig.global_peak_future_in_24h, "inside the 24 h target",
                                                 np.where(elig.global_peak_before_issue, "before the issue only (trigger bin or earlier)",
                                                          "after the 24 h target only"))
    elig.to_csv(out / "03b_episode_peak_eligibility.csv", index=False)
    n = len(elig)
    print(elig.peak_class_at_first_issue.value_counts().to_string())
    print(pd.crosstab(elig.peak_class_at_first_issue, elig.target_has_ap_ge48).to_string())
    print("episode maximum both before the issue and inside the target:", int((elig.global_peak_before_issue & elig.global_peak_future_in_24h).sum()))

    # all-episode summary at the first issue, and paired differences per cohort
    rows = []
    for r in ep.itertuples():
        i = pos[r.t0]
        for m in MODELS:
            rows.append({"episode": r.episode, "driver": r.driver, "t0": r.t0, "model": m,
                         **metrics(y[i], pred[m]["ens"][i], pred[m]["raw"][:, i], pred[m]["ps"][:, i], r.t0)})
    summ = pd.DataFrame(rows).merge(elig[["episode", "global_peak_before_issue", "global_peak_future_in_24h", "target_has_ap_ge48"]])
    summ.to_csv(out / "03_all_episode_summary.csv", index=False, float_format="%.3f")
    rng = np.random.default_rng(0)
    cohorts = {"all first issues": np.ones(n, bool), "global peak inside the 24 h target": elig.global_peak_future_in_24h.to_numpy(),
               "target has a bin with ap >= 48": elig.target_has_ap_ge48.to_numpy(),
               "no target bin with ap >= 48": ~elig.target_has_ap_ge48.to_numpy()}
    wide = {k: summ.pivot(index="episode", columns="model", values=k).reindex(elig.episode) for k in
            ("MAE_0_9h", "MAE_9_24h", "MAE_0_24h", "target_window_peak_error")}
    diffs = []
    for cname, mask in cohorts.items():
        idx = np.flatnonzero(mask)
        draws = rng.integers(0, len(idx), (args.boot, len(idx)))
        for a, b in PAIRS:
            for k, w in wide.items():
                v = (w[b].abs() - w[a].abs()).to_numpy()[idx] if k.endswith("error") else (w[b] - w[a]).to_numpy()[idx]
                boot = v[draws].mean(1)
                diffs.append({"cohort": cname, "n_episodes": len(idx), "comparison": f"{b} − {a}",
                              "metric": "abs_" + k if k.endswith("error") else k, "diff": v.mean(),
                              "ci95_lo": np.percentile(boot, 2.5), "ci95_hi": np.percentile(boot, 97.5)})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "03c_cohort_paired_differences.csv", index=False, float_format="%.3f")

    # the ten events
    sel = select(ep)
    by_ep = ep.set_index("episode")
    ev, met = [], []
    for st, w47, e, anchor, why in sel:
        r = by_ep.loc[e]
        arr = arrivals_of(r, anchor)
        sh = [s for s, k in arr if "shock" in k]
        ref = anchor if anchor is not None else (min(sh, key=lambda s: abs(s - r.t0)) if sh else None)
        q = elig.set_index("episode").loc[e]
        ev.append({"st_id": st, "w47_id": w47, "episode": e, "driver": r.driver, "start": r.start, "end": r.end,
                   "episode_peak_ap": r.peak_ap, "first_peak_time": q.first_peak_time, "trigger_ap": r.trigger_ap, "t0": r.t0,
                   "shock_utc": ref, "shock_source": "" if ref is None else "W47" if anchor is not None else "DONKI",
                   "shock_after_issue": None if ref is None else bool(ref > r.t0),
                   "post_issue_shock_lag_h": None if ref is None else round((ref - r.t0).total_seconds() / 3600, 2),
                   "n_triggered_issues": int(r.n_triggered_issues),
                   "sw_window_valid_frac": it.sw_valid_frac[r.t0], "sw_last_bin_ok": bool(it.sw_last_bin_ok[r.t0]),
                   "global_peak_before_issue": q.global_peak_before_issue,
                   "global_peak_future_in_24h": q.global_peak_future_in_24h, "target_has_ap_ge48": q.target_has_ap_ge48,
                   "models_available": "G0 S0 G1 S2", "selection": why})
        met.append(summ[summ.episode == e].assign(st_id=st))
    ev = pd.DataFrame(ev)
    assert ev.episode.nunique() == 10 and ev.st_id.nunique() == 10
    ev.to_csv(out / "01_selected_events.csv", index=False)
    met = pd.concat(met)
    met = met[["st_id"] + [c for c in met if c != "st_id"]]
    met.to_csv(out / "02_event_metrics.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(ev[["st_id", "episode", "driver", "episode_peak_ap", "trigger_ap", "t0", "post_issue_shock_lag_h", "global_peak_future_in_24h"]].to_string(index=False))

    # cap audit: every triggered issue with an uncapped seed forecast above the cap
    cap = []
    for m in MODELS:
        for i in np.flatnonzero((pred[m]["raw"] > AP_MAX).any(axis=(0, 2))):
            raw = pred[m]["raw"][:, i]
            cap.append({"model": m, "issue_time": t[i], "episode": episode[i], "n_seed_bins_above_cap": int((raw > AP_MAX).sum()),
                        "max_uncapped": raw.max(), "seed_max_uncapped": " / ".join(f"{v:.0f}" for v in raw.max(1)),
                        "observed_target_peak_ap": y[i].max(), "mae_uncapped": np.abs(raw.mean(0) - y[i]).mean(),
                        "mae_capped": np.abs(pred[m]["ens"][i] - y[i]).mean(),
                        "is_first_issue_of_a_selected_event": bool(t[i] in set(ev.t0))})
    cap = pd.DataFrame(cap).sort_values(["issue_time", "model"])
    cap.to_csv(out / "04_cap_audit.csv", index=False, float_format="%.2f")
    print(f"cap audit: {len(cap)} model-issues above the cap; in the ten first issues: {int(cap.is_first_issue_of_a_selected_event.sum())}")

    # probabilistic scores of the three-seed mixture
    prob = []
    firsts = np.array([pos[x] for x in ep.t0])
    for scope, idx in (("ten selected events, first issue", np.array([pos[x] for x in ev.t0])), ("all first issues", firsts),
                       ("all triggered issues", np.arange(len(t)))):
        o = (y[idx] >= THRESHOLD).astype(float)
        for m in MODELS:
            mx = pred[m]["mix"]
            prob.append({"scope": scope, "n_issues": len(idx), "model": m, "base_rate_ap_ge48": o.mean(),
                         "brier_ap_ge48": ((mx["p48"][idx] - o) ** 2).mean(), "brier_climatology": (o.mean() * (1 - o.mean())),
                         "cover68": ((y[idx] >= mx["lo68"][idx]) & (y[idx] <= mx["hi68"][idx])).mean(),
                         "cover95": ((y[idx] >= mx["lo95"][idx]) & (y[idx] <= mx["hi95"][idx])).mean()})
    pd.DataFrame(prob).to_csv(out / "05_probability_metrics.csv", index=False, float_format="%.4f")

    # figures
    def draw(name, title, r, t0, anchor):
        i = pos[t0]
        ens = {m: pred[m]["ens"][i] for m in MODELS}
        mix = {m: {k: v[i] for k, v in pred[m]["mix"].items()} for m in ("G0", "G1")}
        lines = [f"issue t0 {t0:%Y-%m-%d %H} UT   trigger bin ap {it.trigger_ap[t0]:.0f}   target [t0, t0 + 24 h)   "
                 f"observed max in target {y[i].max():.0f}   episode peak {r.peak_ap:.0f}",
                 "model  max in target  MAE 0-9 h  MAE 9-24 h  seeds' MAE 0-24 h   seed forecasts above 400 (largest)"]
        for m in MODELS:
            k = metrics(y[i], ens[m], pred[m]["raw"][:, i], pred[m]["ps"][:, i], t0)
            lines.append(f"{m:<5}  {k['predicted_target_peak_ap']:>13.0f}  {k['MAE_0_9h']:>9.1f}  {k['MAE_9_24h']:>10.1f}  "
                         f"{k['seed_mae_min']:>6.1f} - {k['seed_mae_max']:<6.1f}    "
                         + (f"{k['n_above_cap']} ({k['max_uncapped']:.0f})" if k["cap_flag"] else "none"))
        lines.append("Level 1 (retrospective). Solar wind: 3-hour OMNI bins as read by G1 / S2 (gaps: missing). Darker band: first 9 h.")
        lines.append("Dashed lines: observed arrivals, hours relative to t0. Prior-issued ENLIL arrival forecast: not collected.")
        arr = [(s, f"{k.split(' (')[0]} {(s - t0).total_seconds() / 3600:+.1f} h" + (", after issue" if s > t0 else ""))
               for s, k in arrivals_of(r, anchor)]
        event_figure(out / name, title, "\n".join(lines), f3, t0, ens, mix, y[i], arr)

    for row in ev.itertuples():
        r = by_ep.loc[row.episode]
        anchor = row.shock_utc if row.shock_source == "W47" else None
        note = "  ·  episode peak already observed before issue" if row.global_peak_before_issue and not row.global_peak_future_in_24h else ""
        draw(f"event_{row.st_id}", f"{row.st_id}  episode {row.episode}  ·  {row.driver}  ·  peak ap {row.episode_peak_ap:.0f}  ·  "
             f"first triggered issue {row.t0:%Y-%m-%d %H} UT{note}", r, row.t0, anchor)
    ta = pd.Timestamp(AUDIT_ISSUE)
    draw("audit_2024-05-11T03", f"Cap audit  ·  episode {int(episode[pos[ta]])}  ·  issue {ta:%Y-%m-%d %H} UT (not a first issue): "
         "the uncapped G1 forecast reached 5,258", by_ep.loc[int(episode[pos[ta]])], ta, pd.Timestamp(ANCHORS[0][2]))

    fig, axes = plt.subplots(2, 5, figsize=(17, 6.6))
    for ax, row in zip(axes.ravel(), ev.itertuples()):
        forecast_panel(ax, f3, row.t0, {m: pred[m]["ens"][pos[row.t0]] for m in MODELS}, compact=True)
        style_axis(ax, "")
        ax.set_title(f"{row.st_id}  {row.driver}  peak {row.episode_peak_ap:.0f}\nt0 {row.t0:%Y-%m-%d %H} UT", fontsize=9, color=INK, loc="left")
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d\n%H"))
    axes[0, 0].set_ylabel("ap (3-hourly)", fontsize=9)
    axes[1, 0].set_ylabel("ap (3-hourly)", fontsize=9)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Ten storm episodes at their first triggered issue: observed ap and the 24-hour forecasts of four models "
                 "(vertical line: issue; darker band: first 9 h; dotted: ap = 48)", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out / "montage_10_storms.png", dpi=150); fig.savefig(out / "montage_10_storms.pdf"); plt.close(fig)

    drv = pd.Series(ep.set_index("episode").driver.reindex(episode).to_numpy())
    kinds = ["CME", "HSS", "mixed", "unknown"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    lead = np.arange(H) * 3 + 1.5
    for ax, k in zip(axes, kinds):
        g = (drv == k).to_numpy()
        for m in MODELS:
            ax.plot(lead, np.abs(pred[m]["ens"][g] - y[g]).mean(0), color=STYLE[m][0], ls=STYLE[m][1], lw=2, marker="o", ms=4, label=m)
        ax.set_title(f"{k}: {int(g.sum())} triggered issues, {len(np.unique(episode[g]))} episodes", fontsize=9, color=INK, loc="left")
        ax.set_xticks(np.arange(0, 25, 3)); ax.set_xlabel("hours after issue", fontsize=9, color=INK)
        ax.axvspan(0, 9, color="#000000", alpha=0.05, lw=0)
        style_axis(ax, "")
    axes[0].set_ylabel("3-hourly MAE [ap]", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    fig.suptitle("MAE by lead time and driver class, all 383 triggered test issues (forecasts capped at 400)", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "leadtime_mae_by_driver.png", dpi=150); fig.savefig(out / "leadtime_mae_by_driver.pdf"); plt.close(fig)

    w = met.pivot(index="st_id", columns="model", values="MAE_0_24h")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (a, b) in zip(axes, PAIRS[:3]):
        d = (w[b] - w[a]).iloc[::-1]
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.hlines(d.index, 0, d.to_numpy(), color=GRID, lw=3)
        ax.scatter(d.to_numpy(), d.index, s=46, color=STYLE[b][0], zorder=3, edgecolor="white", linewidth=1)
        for name, v in d.items():
            ax.annotate(f"{v:+.1f}", (v, name), xytext=(6 if v >= 0 else -6, 0), textcoords="offset points", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8, color=INK)
        ax.set_title(f"{b} − {a}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("difference in MAE 0–24 h [ap]", fontsize=8, color=INK)
        ax.margins(x=0.25)
        style_axis(ax, "")
    fig.suptitle("Paired differences at the first triggered issue of the ten events; negative: the first-named model is better "
                 "(illustrative, not a sample)", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "event_delta_mae.png", dpi=150); fig.savefig(out / "event_delta_mae.pdf"); plt.close(fig)

    print(met.pivot(index="st_id", columns="model", values="MAE_0_24h")[list(MODELS)].round(1).to_string())
    print(diffs[diffs.metric == "MAE_0_24h"].round(2).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
