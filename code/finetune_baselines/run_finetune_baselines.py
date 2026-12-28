# -*- coding: utf-8 -*-
"""Fine-tune TOPIQ-NR / MUSIQ / NIMA on H420 target crops using the fixed 5 folds.

Outputs 420 out-of-fold predictions per model, 5PL-based metrics, and paired
bootstrap comparisons against existing NSTC / target-only Ridge / NIMA rows.
Model caches and all outputs stay on D:.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401  (sets TORCH_HOME/HF_HOME/HF_*_OFFLINE before torch)

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RESULTS = BASE / "results"
LOGS = BASE / "logs"
IMG_DIR = Path(r"D:\2026_04_13_output_iqa\patch_images\精选")
ALPHAS = None

MODEL_IMAGES = {
    "topiq_nr": ("topiq", 256),
    "musiq": ("musiq", 512),
    "nima": ("nima", 299),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _logistic_5p(x, b1, b2, b3, b4, b5):
    z = np.clip(-(x - b3) / np.abs(b4), -50, 50)
    b5 = np.clip(b5, 0.01, 10.0)
    return b1 + (b2 - b1) / (1.0 + np.exp(z)) ** b5


def metrics(pred, target):
    pred = np.asarray(pred, float)
    target = np.asarray(target, float)
    ok = np.isfinite(pred) & np.isfinite(target)
    pred, target = pred[ok], target[ok]
    if len(pred) < 5 or np.std(pred) < 1e-12:
        return {"n": int(len(pred)), "plcc": np.nan, "srcc": np.nan,
                "krcc": np.nan, "mae": np.nan}
    b1, b2 = np.percentile(target, 5), np.percentile(target, 95)
    p0 = [b1, b2, np.median(pred), (pred.max() - pred.min()) / 4 + 1e-6, 1.0]
    try:
        popt, _ = curve_fit(_logistic_5p, pred, target, p0=p0, maxfev=8000,
                            bounds=([-np.inf, -np.inf, -np.inf, 1e-6, 1e-6],
                                    [np.inf, np.inf, np.inf, np.inf, np.inf]))
        fit = _logistic_5p(pred, *popt)
    except Exception:
        b, a = np.polyfit(pred, target, 1)
        fit = a + b * pred
    return {
        "n": int(len(pred)),
        "plcc": float(abs(pearsonr(fit, target)[0])),
        "srcc": float(abs(spearmanr(pred, target).statistic)),
        "krcc": float(abs(kendalltau(pred, target).statistic)),
        "mae": float(np.mean(np.abs(fit - target))),
    }


def load_table():
    human = pd.read_csv(DATA / "human_mos_aligned_420.csv")
    folds = pd.read_csv(DATA / "e3_cv_folds_420.csv")
    df = human.merge(folds[["patch_id", "fold"]], on="patch_id", how="left", validate="one_to_one")
    if "fold" not in df.columns or df["fold"].isna().any():
        feat = pd.read_csv(DATA / "nested_teacher_features_420.csv")
        df = human.merge(feat[["patch_id", "fold"]], on="patch_id", how="left", validate="one_to_one")
    df["image_path"] = df["patch_id"].map(lambda p: str(IMG_DIR / f"{p}.jpg"))
    assert len(df) == 420 and df["fold"].notna().all()
    missing = [p for p in df["image_path"] if not Path(p).exists()]
    assert not missing, f"missing images: {missing[:5]}"
    return df


class H420Images(Dataset):
    """Cache resized target crops in CPU memory for fast epochs."""

    def __init__(self, df: pd.DataFrame, size: int):
        self.df = df.reset_index(drop=True)
        self.size = size
        imgs = []
        for p in self.df["image_path"]:
            im = Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)
            imgs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0)
        self.images = torch.stack(imgs, dim=0)
        self.labels = self.df["mos_primary"].astype(float).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.images[i], torch.tensor(self.labels[i], dtype=torch.float32), i


def build_net(model_name: str, device="cuda"):
    import pyiqa
    metric = pyiqa.create_metric(model_name, as_loss=False, device=device)
    net = metric.net
    net.to(device)
    return net


def get_model_inputs(model_name, net, x):
    """x: batch of RGB tensors in [0,1]. Return tensor accepted by net.forward."""
    if model_name == "musiq":
        from pyiqa.archs.musiq_arch import get_multiscale_patches
        x_scaled = (x - 0.5) * 2
        return get_multiscale_patches(x_scaled, **net.data_preprocess_opts)
    return x


def forward_scalar(model_name, net, x, training: bool):
    if model_name == "musiq":
        if training:
            net.train()
            inp = get_model_inputs(model_name, net, x)
            out = net(inp)
        else:
            net.eval()
            out = net(x)
    else:
        net.train(training)
        out = net(x)
    out = out.reshape(-1)
    return out


def predict_mosiq_eval(model_name, net, images, bs=4, device="cuda"):
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(images), bs):
            x = images[i:i + bs].to(device)
            out = net(x) if model_name == "musiq" else net(x)
            outs.append(out.reshape(-1).detach().cpu())
    return torch.cat(outs, dim=0).numpy()


def make_optimizer(model_name, net, lr_backbone, lr_head, weight_decay):
    backbone_params, head_params = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head") or n.startswith("score_linear") or n.startswith("classifier"):
            head_params.append(p)
        else:
            backbone_params.append(p)
    groups = [
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ]
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def train_one_fold(df, model_name, fold, args, device):
    set_seed(args.seed + fold)
    tr_df = df[df["fold"] != fold].reset_index(drop=True)
    te_df = df[df["fold"] == fold].reset_index(drop=True)
    size = MODEL_IMAGES[model_name][1]
    tr_ds = H420Images(tr_df, size)
    te_ds = H420Images(te_df, size)

    net = build_net(model_name, device)
    net.train()

    # ---- zero-shot output statistics on training fold (for affine scaling) ----
    net.eval()
    with torch.no_grad():
        zs = []
        for i in range(0, len(tr_ds), args.eval_bs):
            x = tr_ds.images[i:i + args.eval_bs].to(device)
            out = net(x) if model_name == "musiq" else net(x)
            zs.append(out.reshape(-1).detach().cpu())
        zs = torch.cat(zs).numpy().astype(float)
    p_mu, p_sd = float(np.nanmean(zs)), float(np.nanstd(zs))
    p_sd = p_sd if p_sd > 1e-6 else 1.0
    y_tr = tr_ds.labels.astype(float)
    y_mu, y_sd = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-8)
    print(f"  [{model_name} fold {fold}] zero-shot p_mu={p_mu:.4f} p_sd={p_sd:.4f} "
          f"train y_mu={y_mu:.3f} y_sd={y_sd:.3f}", flush=True)

    lr_b = args.lr_backbone
    lr_h = args.lr_head
    if model_name == "musiq":
        # MUSIQ is a large transformer; use a smaller learning rate
        lr_b = args.lr_backbone * 0.5
        lr_h = args.lr_head * 0.5
    opt = make_optimizer(model_name, net, lr_b, lr_h, args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-7)
    loss_fn = nn.MSELoss()

    n = len(tr_ds)
    bs = args.batch_size if model_name != "musiq" else args.musiq_batch_size
    rng = np.random.RandomState(args.seed + 1000 + fold)
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(n)
        total, nb = 0.0, 0
        t0 = time.time()
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            x = tr_ds.images[idx].to(device)
            y = tr_ds.labels[idx].astype(np.float32)
            y = (y - y_mu) / y_sd
            y = torch.tensor(y, dtype=torch.float32, device=device)
            if args.flip and random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            out = forward_scalar(model_name, net, x, training=True)
            pred_z = (out - p_mu) / p_sd
            loss = loss_fn(pred_z, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(x)
            nb += len(x)
        sched.step()
        print(f"  [{model_name} fold {fold}] epoch {ep+1}/{args.epochs} "
              f"loss={total/max(nb,1):.4f} time={time.time()-t0:.1f}s", flush=True)

    # ---- predict held-out fold ----
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(te_ds), args.eval_bs):
            x = te_ds.images[i:i + args.eval_bs].to(device)
            out = net(x) if model_name == "musiq" else net(x)
            preds.append(out.reshape(-1).detach().cpu())
    pred_raw = torch.cat(preds).numpy().astype(float)
    pred_z = (pred_raw - p_mu) / p_sd
    pred_mos = pred_z * y_sd + y_mu
    y_te = te_df["mos_primary"].astype(float).values
    m = metrics(pred_mos, y_te)
    print(f"  [{model_name} fold {fold}] TEST SRCC={m['srcc']:.4f} "
          f"PLCC={m['plcc']:.4f} KRCC={m['krcc']:.4f} MAE={m['mae']:.4f}", flush=True)
    out = te_df[["patch_id", "fold", "mos_primary"]].copy()
    out["pred"] = pred_mos
    out["model"] = model_name
    out["seed"] = args.seed
    return out, m


def ensure_oof(df, model_name, args, device):
    oof_path = RESULTS / f"finetune_oof_{model_name}_seed{args.seed}.csv"
    if oof_path.exists() and not args.force:
        print(f"Using existing OOF: {oof_path}", flush=True)
        return pd.read_csv(oof_path)
    parts = []
    rows = []
    t0 = time.time()
    folds = [0] if args.pilot else list(args.folds)
    for fold in folds:
        part, m = train_one_fold(df, model_name, fold, args, device)
        parts.append(part)
        rows.append({"model": model_name, "fold": fold, **m})
    oof = pd.concat(parts, ignore_index=True).sort_values("patch_id")
    if args.pilot:
        out = oof.rename(columns={"mos_primary": "y_true"})
        out.to_csv(RESULTS / f"finetune_pilot_{model_name}_seed{args.seed}.csv", index=False,
                   encoding="utf-8-sig")
        print(f"Pilot finished in {time.time()-t0:.1f}s", flush=True)
        return out
    assert len(oof) == 420 and oof["pred"].notna().all()
    oof = oof.rename(columns={"mos_primary": "y_true"})
    oof.to_csv(oof_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(RESULTS / f"finetune_metrics_by_fold_{model_name}_seed{args.seed}.csv",
                              index=False, encoding="utf-8-sig")
    print(f"Saved {oof_path} in {time.time()-t0:.1f}s", flush=True)
    return oof


def metric_rows_from_oof(oof):
    ms = []
    for col in [c for c in oof.columns if c not in ("patch_id", "y_true", "fold", "seed", "mos_primary")]:
        m = metrics(oof[col].values, oof["y_true"].values)
        ms.append({"model": col, **m})
    return pd.DataFrame(ms)


def paired_bootstrap(oof, comparisons, n_boot=10000, seed=20261222):
    y = oof["y_true"].values.astype(float)
    rng = np.random.RandomState(seed)
    n = len(y)
    out = []
    for a, b in comparisons:
        va = oof[a].values.astype(float)
        vb = oof[b].values.astype(float)
        d0 = abs(spearmanr(va, y).statistic) - abs(spearmanr(vb, y).statistic)
        ds = np.empty(n_boot)
        for k in range(n_boot):
            idx = rng.randint(0, n, n)
            ds[k] = abs(spearmanr(va[idx], y[idx]).statistic) - abs(spearmanr(vb[idx], y[idx]).statistic)
        out.append({"a": a, "b": b, "delta_srcc": float(d0),
                    "ci_low": float(np.percentile(ds, 2.5)),
                    "ci_high": float(np.percentile(ds, 97.5)),
                    "n_boot": n_boot})
        print(f"  {a} - {b}: {d0:+.4f} [{out[-1]['ci_low']:+.4f}, {out[-1]['ci_high']:+.4f}]",
              flush=True)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["topiq_nr", "musiq", "nima"],
                    choices=list(MODEL_IMAGES.keys()))
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--musiq_batch_size", type=int, default=1)
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--lr_backbone", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--flip", action="store_true", default=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    df = load_table()
    print("loaded H420:", len(df), "folds:", df["fold"].value_counts().to_dict())

    for name in args.models:
        print(f"\n===== {name} =====", flush=True)
        oof = ensure_oof(df, name, args, device)
        print("OOF:", oof.shape)

    if args.pilot:
        print("Pilot mode: skipping full merge/bootstrap", flush=True)
        return

    # Combine all available OOF models (same seed) for metrics/bootstrap
    files = sorted(f for f in RESULTS.glob(f"finetune_oof_*_seed{args.seed}.csv") if f.name != f"finetune_oof_predictions_seed{args.seed}.csv")
    if not files:
        return
    merged = None
    for f in files:
        name = f.stem.replace(f"finetune_oof_", "").replace(f"_seed{args.seed}", "")
        d = pd.read_csv(f)[["patch_id", "y_true", "pred"]].rename(columns={"pred": name})
        merged = d if merged is None else merged.merge(d[["patch_id", name]], on="patch_id", how="inner")
    ref = pd.read_csv(DATA / "final_oof_predictions_420.csv")
    keep = ["patch_id", "nstc_full", "ridge_target", "nima_target", "old_pgt8", "old_raw11"]
    merged = merged.merge(ref[keep], on="patch_id", how="left", validate="one_to_one")
    merged.to_csv(RESULTS / f"finetune_oof_predictions_seed{args.seed}.csv", index=False,
                  encoding="utf-8-sig")
    # metrics for all columns
    model_cols = [c for c in merged.columns if c not in ("patch_id", "y_true")]
    rows = [{"model": c, **metrics(merged[c].values, merged["y_true"].values)} for c in model_cols]
    mdf = pd.DataFrame(rows)
    mdf.to_csv(RESULTS / f"finetune_metrics_seed{args.seed}.csv", index=False, encoding="utf-8-sig")
    print("\nMETRICS:\n", mdf.round(4).to_string(index=False), flush=True)

    ft = [c for c in merged.columns if c in MODEL_IMAGES]
    refs = ["nstc_full", "ridge_target", "nima_target", "old_pgt8"]
    comps = [(a, b) for a in ft for b in refs] + [(ft[i], ft[j]) for i in range(len(ft)) for j in range(i+1, len(ft))]
    if comps:
        print("\nPAIRED BOOTSTRAP:", flush=True)
        bdf = paired_bootstrap(merged, comps, n_boot=10000, seed=args.seed)
        bdf.to_csv(RESULTS / f"finetune_paired_bootstrap_seed{args.seed}.csv", index=False, encoding="utf-8-sig")
    meta = {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "musiq_batch_size": args.musiq_batch_size,
            "lr_backbone": args.lr_backbone, "lr_head": args.lr_head,
            "image_sizes": {k: v[1] for k, v in MODEL_IMAGES.items()},
            "device": device}
    (RESULTS / "finetune_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nSaved outputs to", RESULTS, flush=True)


if __name__ == "__main__":
    main()



