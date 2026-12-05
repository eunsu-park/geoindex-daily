"""Storm-triggered work order (2026-12-03), Gate B: 3-hour ap from every-3-hour issue times, with or without solar wind.

Dataset: scripts/build_storm_dataset.py ($GEOINDEX_DAILY_DATA/storm_trigger/storm3h_*.parquet; vault
`planning/storm-trigger-gate-a.md` §9). A sample issued at t (a 3-hour bin boundary) has

* time series: the 8 L bins [t − L days, t): log1p ap, log10 X-ray mean and maximum, and with --sw the solar wind
  group (A plasma, B IMF, C both, D + Bx) followed by one mask channel per variable; density and temperature enter
  as log10; a bin below the coverage rule is set to the training mean (0 after standardisation) with mask 0;
* images (--model full): the 4 L SDO slots and 12 L LASCO running-difference slots strictly before t
  (IssueTimeFrames; LASCO through storm3h_lasco_fill.parquet);
* target: log1p ap of the H bins from t. Gaussian head and loss as in ap3h_train.py. Point forecasts are capped at
  ap = 400, the index's largest value (rule fixed 2026-12-05 after the pilot's solar wind models forecast up to 5,258):
  in the validation MAE that selects checkpoints and in the scores; the saved mu is the raw output.

Models of the work order: G0 `--origins all`; G1 `--origins all --sw C`; S1 / S3 `--origins storm [--sw C]`;
S0 / S2 the same with `--init-tag <G0 or G1 tag>` (fine-tune that tag's checkpoint of the same split and seed in
--out-dir, with its scalers). `--origins storm` trains and scores on the triggered origins only.

--split A: split A's training / validation / test years. --split cv<k>: storm-blocked fold k inside 2010–2021
(training origins purged around the fold, storm.cv_train_mask; no test predictions). --split Afull with
--fixed-epochs: training and validation years together, no selection. Checkpoints are kept for the lowest
validation 3-hour MAE over all origins (`selall`, all-origin models only) and over the triggered origins
(`selstorm`); early stopping follows --select. --epoch-samples draws that many training origins per epoch
(neighbouring origins share 15 of 16 SDO frames).

    python scripts/storm3h_train.py --split A --tag g0 --grad-checkpoint --epoch-samples 6000              # G0
    python scripts/storm3h_train.py --split A --tag g1 --sw C --grad-checkpoint --epoch-samples 6000       # G1
    python scripts/storm3h_train.py --split A --tag s0 --origins storm --init-tag g0 --lr 3e-5             # S0
    python scripts/storm3h_train.py --model ts --split cv0 --tag t0 --seeds 0                              # check

Outputs in --out-dir (default $GEOINDEX_DAILY_DATA/storm3h/): <tag>_preds_<split>_<model>_<origins>_sw<sw>_sel<sel>
_L<L>_s<seed>.npz (per evaluated set: issue times, triggered flag, y (N, H) ap, mu / sigma in log1p ap),
<tag>_log_*.csv, <tag>_scores.csv, <tag>_manifest.csv, ckpt/ (state, scalers, arguments).
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")    # see lead1_image.py

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset, RandomSampler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geoindex_daily.ap3h import BINS, gaussian_nll, scores  # noqa: E402
from geoindex_daily.daily_index import default_data_dir  # noqa: E402
from geoindex_daily.image_data import IssueTimeFrames  # noqa: E402
from geoindex_daily.models.image_fusion import ImageFusion  # noqa: E402
from geoindex_daily.models.ts_cnn import default_device  # noqa: E402
from geoindex_daily.storm import AP_MAX, SW_C, cv_train_mask  # noqa: E402

BASE_COLS = ["ap_t", "xray_mean_log", "xray_max_log"]
SW_GROUPS = {"none": [], "A": ["vsw", "np", "tp"], "B": ["by_gsm", "bz_gsm", "f"], "C": SW_C, "D": SW_C + ["bx_gse"]}
LOG_VARS = ("np", "tp")


def feature_table(feat: pd.DataFrame, sw: str, ffill_bins: int) -> tuple[pd.DataFrame, list[str]]:
    """The per-bin model inputs: base columns, then the solar wind values (NaN where missing), then their masks."""
    f = pd.DataFrame({"ap_t": np.log1p(feat["ap"])}, index=feat.index)
    f[BASE_COLS[1:]] = feat[BASE_COLS[1:]].ffill(limit=ffill_bins)                 # as ap3h_train.py
    for v in SW_GROUPS[sw]:
        f[v] = np.log10(feat[v].where(feat[v] > 0)) if v in LOG_VARS else feat[v]
    for v in SW_GROUPS[sw]:
        f[f"m_{v}"] = f[v].notna().astype(float)
    return f, BASE_COLS + SW_GROUPS[sw]


def windows(f: pd.DataFrame, times: pd.DatetimeIndex, n_in: int, H: int):
    """X (N, n_in, F) over the bins [t − n_in, t) and Y (N, H) = log1p ap of the bins [t, t + H)."""
    pos = f.index.get_indexer(times)
    assert (pos >= n_in).all() and (pos + H <= len(f)).all(), "issue time outside the feature table"
    F, A = f.to_numpy(float), f["ap_t"].to_numpy(float)
    return np.stack([F[p - n_in: p] for p in pos]), np.stack([A[p: p + H] for p in pos])


class Samples(Dataset):
    """(SDO, LASCO, ts, y) with images, (ts, y) without."""

    def __init__(self, ts, y, sdo=None, lasco=None):
        self.ts, self.y, self.sdo, self.lasco = torch.from_numpy(ts), torch.from_numpy(y), sdo, lasco

    def __len__(self):
        return len(self.ts)

    def __getitem__(self, i):
        if self.sdo is None:
            return self.ts[i], self.y[i]
        return self.sdo[i], self.lasco[i], self.ts[i], self.y[i]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "ap_lead1.yaml"))
    p.add_argument("--model", choices=["full", "ts"], default="full")
    p.add_argument("--origins", choices=["all", "storm"], default="all")
    p.add_argument("--sw", choices=list(SW_GROUPS), default="none")
    p.add_argument("--split", default="A", help="A, Afull or cv0 .. cv4")
    p.add_argument("--lengths", nargs="+", type=int, default=[4])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--horizon-days", type=int, default=1)
    p.add_argument("--init-tag", default=None, help="fine-tune this tag's checkpoint (same split, seed) from --out-dir")
    p.add_argument("--init-select", choices=["all", "storm", "last"], default="all", help="which checkpoint of --init-tag")
    p.add_argument("--trainable", choices=["all", "head"], default="all", help="head: only the fusion head is updated")
    p.add_argument("--select", choices=["all", "storm"], default=None, help="early-stopping criterion "
                   "(default: all for --origins all, storm for --origins storm)")
    p.add_argument("--fixed-epochs", type=int, default=None, help="train this many epochs, keep the last state")
    p.add_argument("--epoch-samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="smoke test: this many samples per set")
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--tag", default="g0")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()
    select = args.select or ("all" if args.origins == "all" else "storm")
    if args.origins == "storm" and select == "all":
        raise SystemExit("--origins storm is validated on the triggered origins only")
    if args.split == "Afull" and args.fixed_epochs is None:
        raise SystemExit("--split Afull has no validation set: give --fixed-epochs")

    cfg = yaml.safe_load(Path(args.config).read_text())
    icfg, lcfg = cfg["image_model"], cfg["lasco12f"]
    data = default_data_dir()
    out = Path(args.out_dir) if args.out_dir else data / "storm3h"
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    cache = data / "frames1024"
    H = BINS * args.horizon_days
    epochs, patience = args.fixed_epochs or args.epochs or icfg["max_epochs"], args.patience or icfg["patience"]
    tcfg = icfg if args.model == "full" else cfg["ts_cnn"]
    batch, lr = args.batch or tcfg["batch_size"], args.lr or tcfg["lr"]
    device = torch.device(args.device) if args.device else default_device()
    use_amp = (device.type == "cuda") and not args.no_amp
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""

    # ---- samples ----------------------------------------------------------------------------
    st = data / "storm_trigger"
    f, cols = feature_table(pd.read_parquet(st / "storm3h_features.parquet"), args.sw, BINS * cfg["ffill_days"])
    d = pd.read_parquet(st / "storm3h_issue_times.parquet")
    d = d[d[f"use_{24 * args.horizon_days}"]].reset_index(drop=True)
    t, trig = pd.DatetimeIndex(d.issue_time), d.triggered.to_numpy()
    if args.split.startswith("cv"):
        k = int(args.split[2:])
        sets = {"train": cv_train_mask(t, d.cv_fold.to_numpy(), k), "val": d.cv_fold.to_numpy() == k}
    elif args.split == "Afull":
        sets = {"train": d.split.isin(["train", "val"]).to_numpy(), "test": (d.split == "test").to_numpy()}
    else:
        sets = {s: (d.split == s).to_numpy() for s in ("train", "val", "test")}
    if args.origins == "storm":
        sets = {s: m & trig for s, m in sets.items()}
    if args.limit:
        for s, m in sets.items():
            idx = np.flatnonzero(m)
            idx = np.r_[idx[trig[idx]][: args.limit // 2], idx[~trig[idx]][: args.limit - args.limit // 2]]
            sets[s] = np.zeros(len(d), bool); sets[s][idx] = True
    fill = pd.read_parquet(st / "storm3h_lasco_fill.parquet").set_index("slot_time").source_slot
    sdo_step, las_step = 24 // len(cfg["slot_hours"]), 24 // len(lcfg["slot_hours"])
    print(f"model {args.model} origins {args.origins} sw {args.sw} split {args.split} H {H} device {device} amp {use_amp}; "
          + " ".join(f"{s} {int(m.sum())} ({int((m & trig).sum())} triggered)" for s, m in sets.items()), flush=True)

    for L in args.lengths:
        n_in = BINS * L
        X, Y = windows(f, t, n_in, H)
        nv = len(cols)                                    # value channels; the masks follow and are not scaled
        tag0 = f"{args.split}_{args.model}_{args.origins}_sw{args.sw}"

        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            tag = f"{tag0}_L{L}_s{seed}"
            init = None
            if args.init_tag:
                init = torch.load(out / "ckpt" / f"{args.init_tag}_{args.split}_{args.model}_all_sw{args.sw}_"
                                  f"sel{args.init_select}_L{L}_s{seed}.pt", map_location="cpu", weights_only=False)
                xm, xs, ym, ys = init["xm"], init["xs"], init["ym"], init["ys"]      # the base model's scalers
            else:
                v = X[sets["train"]][:, :, :nv].reshape(-1, nv)
                xm, xs = np.nanmean(v, 0), np.nanstd(v, 0) + 1e-8
                ym, ys = float(Y[sets["train"]].mean()), float(Y[sets["train"]].std())
            Xs = X.copy()
            Xs[:, :, :nv] = np.nan_to_num((X[:, :, :nv] - xm) / xs, nan=0.0)
            Xs, Yz = Xs.astype(np.float32), ((Y - ym) / ys).astype(np.float32)
            assert np.isfinite(Xs).all() and np.isfinite(Yz).all()

            def loader(mask, train=False):
                g = torch.Generator().manual_seed(seed)
                sdo = las = None
                if args.model == "full":
                    sdo = IssueTimeFrames(cache, t[mask], 4 * L, sdo_step, lcfg["sdo_channels"])
                    las = IssueTimeFrames(cache, t[mask], 12 * L, las_step, (lcfg["channel"],), fill=fill)
                ds = Samples(Xs[mask], Yz[mask], sdo, las)
                sampler = (RandomSampler(ds, num_samples=min(args.epoch_samples or len(ds), len(ds)), generator=g)
                           if train else None)
                w = args.workers if args.model == "full" else 0
                return DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=w,
                                  pin_memory=device.type == "cuda", persistent_workers=w > 0)

            def unpack(b):
                if len(b) == 2:
                    return None, None, b[0].to(device), b[1].to(device)
                return (b[0].to(device, non_blocking=True), b[1].to(device, non_blocking=True),
                        b[2].to(device), b[3].to(device))

            full = args.model == "full"
            model = ImageFusion(len(lcfg["sdo_channels"]) if full else 0, Xs.shape[-1], widths=tuple(icfg["widths"]),
                                ts_width=cfg["ts_cnn"]["width"], hidden=icfg["hidden"], dropout=icfg["dropout"],
                                lasco_channels=1 if full else 0, grad_checkpoint=args.grad_checkpoint, out_dim=2 * H,
                                ts_pool="avg_last").to(device)
            if init is not None:
                model.load_state_dict(init["state"])
            if args.trainable == "head":
                for name, q in model.named_parameters():
                    q.requires_grad = name.startswith("head.")
            params = [q for q in model.parameters() if q.requires_grad]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=icfg["weight_decay"])
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            def set_train():
                model.train()
                if args.trainable == "head":                # frozen branches keep their batch-norm statistics
                    for m in (model.image, model.lasco, model.ts):
                        if m is not None:
                            m.eval()

            def run_eval(dl):
                """mu, sigma (N, H) in log1p ap."""
                model.eval(); outp = []
                with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
                    for b in dl:
                        img, las, ts, _ = unpack(b)
                        outp.append(model(img, ts, las).float().cpu().numpy())
                o = np.concatenate(outp)
                return o[:, :H] * ys + ym, np.exp(np.clip(o[:, H:], -10, 10) / 2) * ys

            def save(sel):
                torch.save({"state": model.state_dict(), "xm": xm, "xs": xs, "ym": ym, "ys": ys, "cols": list(f.columns),
                            "args": vars(args), "commit": commit}, out / "ckpt" / f"{args.tag}_{tag0}_sel{sel}_L{L}_s{seed}.pt")

            sels = ["last"] if args.fixed_epochs else (["all", "storm"] if args.origins == "all" else ["storm"])
            dl_tr = loader(sets["train"], train=True)
            dl_va = loader(sets["val"]) if "val" in sets and not args.fixed_epochs else None
            vtrig = trig[sets["val"]] if dl_va is not None else None
            y_va = np.expm1(Y[sets["val"]]) if dl_va is not None else None
            logf = open(out / f"{args.tag}_log_{tag}.csv", "w", newline="")
            log = csv.writer(logf); log.writerow(["epoch", "train_nll", "val_mae_3h_all", "val_mae_3h_storm", "seconds"])
            best = {s: (np.inf, 0) for s in sels}
            bad = 0
            for ep in range(1, epochs + 1):
                set_train(); t0 = time.time(); tot = n = 0
                for b in dl_tr:
                    img, las, ts, yb = unpack(b)
                    with torch.autocast(device.type, enabled=use_amp):
                        o = model(img, ts, las)
                    loss = gaussian_nll(o, yb)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    tot += loss.item() * len(yb); n += len(yb)
                v = {"all": np.nan, "storm": np.nan}
                if dl_va is not None:
                    err = np.abs(np.minimum(np.expm1(run_eval(dl_va)[0]), AP_MAX) - y_va)
                    v = {"all": float(err.mean()) if args.origins == "all" else np.nan,
                         "storm": float(err[vtrig].mean()) if vtrig.any() else np.nan}
                log.writerow([ep, tot / max(n, 1), v["all"], v["storm"], round(time.time() - t0)]); logf.flush()
                print(f"  {args.tag} {tag} epoch {ep:3d} nll {tot / max(n, 1):.4f} val MAE(3h) all {v['all']:.3f} "
                      f"storm {v['storm']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                if args.fixed_epochs:
                    continue
                improved = False
                for s in sels:
                    if v[s] < best[s][0] - 1e-4:
                        best[s] = (v[s], ep); save(s)
                        improved = improved or s == select
                bad = 0 if improved else bad + 1
                if bad >= patience:
                    break
            logf.close()
            if args.fixed_epochs:
                best["last"] = (np.nan, epochs); save("last")

            eval_sets = [s for s in ("val", "test") if s in sets and not (s == "val" and args.fixed_epochs)]
            for sel in sels:
                ck = torch.load(out / "ckpt" / f"{args.tag}_{tag0}_sel{sel}_L{L}_s{seed}.pt", map_location=device,
                                weights_only=False)
                model.load_state_dict(ck["state"])
                res, row = {}, {"tag": args.tag, "split": args.split, "model": args.model, "origins": args.origins,
                                "sw": args.sw, "select": sel, "L": L, "H": H, "seed": seed, "best_epoch": best[sel][1],
                                "val_mae_select": best[sel][0], "n_train": int(sets["train"].sum())}
                for s in eval_sets:
                    m = sets[s]
                    mu, sigma = run_eval(loader(m))
                    y = np.round(np.expm1(Y[m]))
                    mu_c = np.minimum(mu, np.log1p(AP_MAX))             # capped point forecast for the scores
                    res.update({f"t_{s}": t[m].to_numpy(), f"trig_{s}": trig[m], f"y_{s}": y, f"mu_{s}": mu, f"sigma_{s}": sigma})
                    row[f"n_{s}"], row[f"n_{s}_storm"] = int(m.sum()), int(trig[m].sum())
                    if args.origins == "all":
                        row.update({f"{s}_{k}": val for k, val in scores(y, mu_c, sigma).items() if not k.startswith("mae_h")})
                    if trig[m].any():
                        g = trig[m]
                        row.update({f"{s}_storm_{k}": val for k, val in scores(y[g], mu_c[g], sigma[g]).items()
                                    if not k.startswith("mae_h")})
                np.savez(out / f"{args.tag}_preds_{tag0}_sel{sel}_L{L}_s{seed}.npz", **res)
                sfile = out / f"{args.tag}_scores.csv"
                pd.DataFrame([row]).to_csv(sfile, mode="a", header=not sfile.exists(), index=False)
                mfile = out / f"{args.tag}_manifest.csv"
                pd.DataFrame([{"model_id": args.tag, "commit": commit, "split": args.split,
                               "issue_schedule": "every 3 h", "trigger": "ap of [t-3h, t) >= 48 (definitive GFZ, level 1)",
                               "training_origins": args.origins, "lookback_days": L, "horizon_h": 3 * H, "seed": seed,
                               "features": " ".join(f.columns), "images": "HMI, AIA 193, AIA 211, LASCO C2 RD" if full else "none",
                               "normalisation": f"training origins of {args.init_tag or 'this run'}; missing solar wind = training mean + mask",
                               "init": args.init_tag or "scratch", "trainable": args.trainable, "select": sel,
                               "epochs": best[sel][1], "lr": lr, "epoch_samples": args.epoch_samples or "all",
                               "checkpoint": f"ckpt/{args.tag}_{tag0}_sel{sel}_L{L}_s{seed}.pt"}]).to_csv(
                    mfile, mode="a", header=not mfile.exists(), index=False)
                msg = "; ".join(f"{s} storm MAE(3h) {row.get(f'{s}_storm_mae_3h', np.nan):.2f}"
                                + (f" all {row[f'{s}_mae_3h']:.2f}" if args.origins == "all" else "") for s in eval_sets)
                print(f"== {args.tag} {tag} sel {sel}: {msg} (epoch {best[sel][1]})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
