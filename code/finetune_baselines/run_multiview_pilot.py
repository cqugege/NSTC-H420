# -*- coding: utf-8 -*-
"""Stage-1 single-fold pilot: multi-view nested-crop fine-tuning vs target-crop-only.

Views per image (K=3):
  1) target crop (B_min)
  2) context box centered on target with area fraction 0.25 (2x linear scale)
  3) whole image
The same shared backbone processes all views; training loss is MSE on the mean
z-scored prediction across views; test prediction is the mean over views.
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _env  # noqa: F401

import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn

import run_finetune_baselines as rfb

BASE = HERE.parent
DATA = BASE / "data"
RESULTS = BASE / "results" / "multiview_pilot"
RESULTS.mkdir(parents=True, exist_ok=True)
SRC_DIR = Path(r"D:\cqu_test_trian_images\cqu_trains\data\images")


def source_path(image_name: str) -> Path:
    p = SRC_DIR / image_name
    if p.exists():
        return p
    return SRC_DIR / (Path(image_name).stem + ".jpg")


def box_views(row, im_w, im_h):
    x1, y1, x2, y2 = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    # context box: area fraction a=0.25 => linear scale = 1/sqrt(0.25) = 2
    s = 2.0
    nw, nh = w * s, h * s
    nx1, nx2 = cx - nw / 2.0, cx + nw / 2.0
    ny1, ny2 = cy - nh / 2.0, cy + nh / 2.0
    nx1 = max(0.0, min(nx1, im_w - 1.0)); nx2 = max(nx1 + 2.0, min(nx2, im_w))
    ny1 = max(0.0, min(ny1, im_h - 1.0)); ny2 = max(ny1 + 2.0, min(ny2, im_h))
    return [(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            (int(round(nx1)), int(round(ny1)), int(round(nx2)), int(round(ny2))),
            (0, 0, int(im_w), int(im_h))]


def make_view_cache(df, size):
    # uint8 tensors to keep RAM modest
    all_imgs = []
    for _, row in df.iterrows():
        im = Image.open(source_path(row["image"])).convert("RGB")
        W, H = im.size
        views = box_views(row, W, H)
        vt = []
        for box in views:
            crop = im.crop(box).resize((size, size), Image.BICUBIC)
            vt.append(torch.from_numpy(np.asarray(crop)).permute(2, 0, 1))
        all_imgs.append(torch.stack(vt, dim=0))  # K,3,H,W uint8
    return torch.stack(all_imgs, dim=0)  # N,K,3,H,W uint8


class MultiViewDataset(torch.utils.data.Dataset):
    def __init__(self, df, cache):
        self.df = df.reset_index(drop=True)
        self.cache = cache
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        return self.cache[i], torch.tensor(self.df.loc[i, "mos_primary"], dtype=torch.float32), i


def zero_shot_stats(net, model_name, cache, train_idx, device, bs=4):
    net.eval()
    vals = []
    with torch.no_grad():
        for i in range(0, len(train_idx), bs):
            idx = train_idx[i:i+bs]
            # target view only index 0
            x = cache[idx, 0].float().div(255.0).to(device)
            out = net(x) if model_name == "musiq" else net(x)
            vals.append(out.reshape(-1).detach().cpu())
    v = torch.cat(vals).numpy().astype(float)
    return float(np.mean(v)), float(np.std(v) + 1e-8)


def train(model_name, fold, args, device):
    rfb.set_seed(args.seed + fold)
    df = rfb.load_table()
    if args.kd_weight > 0:
        toof = pd.read_csv(BASE / "results" / "finetune_oof_predictions_seed20261222.csv")
        toof["yT"] = toof[["musiq", "topiq_nr", "nima"]].mean(axis=1)
        df = df.merge(toof[["patch_id", "yT"]], on="patch_id", how="left", validate="one_to_one")
    else:
        df["yT"] = df["mos_primary"]
    tr_df = df[df["fold"] != fold].reset_index(drop=True)
    te_df = df[df["fold"] == fold].reset_index(drop=True)
    size = rfb.MODEL_IMAGES[model_name][1]
    print(f"[{model_name}] caching {len(df)} images x {args.views} views, size={size}", flush=True)
    cache = make_view_cache(df, size)
    tr_map = df[df["fold"] != fold].index.values  # indices into cache order (df order)
    te_map = df[df["fold"] == fold].index.values
    # cache order follows df order; tr_df is subset; use df rows order indices
    tr_idx = np.where(df["fold"].values != fold)[0]
    te_idx = np.where(df["fold"].values == fold)[0]

    net = rfb.build_net(model_name, device)
    net.eval()
    p_mu, p_sd = zero_shot_stats(net, model_name, cache, tr_idx, device, args.eval_bs)
    y_tr = df.loc[tr_idx, "mos_primary"].astype(float).values
    y_mu, y_sd = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-8)
    print(f"[{model_name}] zero-shot target p_mu={p_mu:.4f} p_sd={p_sd:.4f} "
          f"y_mu={y_mu:.3f} y_sd={y_sd:.3f}", flush=True)

    opt = rfb.make_optimizer(model_name, net, args.lr_backbone, args.lr_head, args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-7)
    loss_fn = nn.MSELoss()
    bs = args.batch_size if model_name != "musiq" else args.musiq_batch_size
    K = args.views
    rng = np.random.RandomState(args.seed + 1000 + fold)
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(tr_idx))
        total = 0.0; nb = 0; t0 = time.time()
        for start in range(0, len(order), bs):
            sel = order[start:start+bs]
            idx = tr_idx[sel]
            y = (df.loc[idx, "mos_primary"].astype(float).values - y_mu) / y_sd
            y = torch.tensor(y, dtype=torch.float32, device=device)
            yt = (df.loc[idx, "yT"].astype(float).values - y_mu) / y_sd
            yt = torch.tensor(yt, dtype=torch.float32, device=device)
            preds = []
            for k in range(K):
                x = cache[idx, k].float().div(255.0).to(device)
                if args.flip and random.random() < 0.5:
                    x = torch.flip(x, dims=[3])
                out = rfb.forward_scalar(model_name, net, x, training=True)
                preds.append((out - p_mu) / p_sd)
            pred = torch.stack(preds, dim=0).mean(dim=0)
            loss = loss_fn(pred, y) + args.kd_weight * loss_fn(pred, yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(sel); nb += len(sel)
        sched.step()
        print(f"  [{model_name} fold {fold}] epoch {ep+1}/{args.epochs} "
              f"loss={total/max(nb,1):.4f} time={time.time()-t0:.1f}s", flush=True)

    # test predictions for each view and mean
    net.eval()
    per_view = []
    with torch.no_grad():
        for k in range(K):
            vals = []
            for i in range(0, len(te_idx), args.eval_bs):
                idx = te_idx[i:i+args.eval_bs]
                x = cache[idx, k].float().div(255.0).to(device)
                out = net(x) if model_name == "musiq" else net(x)
                vals.append(out.reshape(-1).detach().cpu())
            v = torch.cat(vals).numpy().astype(float)
            v_mos = ((v - p_mu) / p_sd) * y_sd + y_mu
            per_view.append(v_mos)
    y_te = df.loc[te_idx, "mos_primary"].astype(float).values
    rows = []
    for k in range(K):
        mm = rfb.metrics(per_view[k], y_te)
        rows.append({"model": model_name, "fold": fold, "view": f"view{k+1}", **mm})
        print(f"  [{model_name}] view{k+1} TEST SRCC={mm['srcc']:.4f} PLCC={mm['plcc']:.4f}", flush=True)
    mean_mos = np.mean(np.stack(per_view, axis=0), axis=0)
    mm = rfb.metrics(mean_mos, y_te)
    rows.append({"model": model_name, "fold": fold, "view": "mean_views", **mm})
    print(f"  [{model_name}] MEAN_VIEWS TEST SRCC={mm['srcc']:.4f} PLCC={mm['plcc']:.4f} "
          f"KRCC={mm['krcc']:.4f} MAE={mm['mae']:.4f}", flush=True)
    out = te_df[["patch_id", "fold", "mos_primary"]].copy()
    out["pred_mean"] = mean_mos
    for k in range(K):
        out[f"pred_v{k+1}"] = per_view[k]
    out.to_csv(RESULTS / f"multiview_{model_name}_fold{fold}_sub{args.seed}_kd{args.kd_weight}.csv", index=False,
               encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(RESULTS / f"multiview_{model_name}_fold{fold}_metrics_kd{args.kd_weight}.csv", index=False,
                              encoding="utf-8-sig")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["topiq_nr", "musiq"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--musiq_batch_size", type=int, default=1)
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--lr_backbone", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--flip", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--kd_weight", type=float, default=0.0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    all_rows = []
    for m in args.models:
        print(f"\n===== multi-view {m} fold {args.fold} =====", flush=True)
        rows = train(m, args.fold, args, device)
        all_rows.extend(rows)
    pd.DataFrame(all_rows).to_csv(RESULTS / f"multiview_all_metrics_seed{args.seed}_kd{args.kd_weight}.csv",
                                  index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()


