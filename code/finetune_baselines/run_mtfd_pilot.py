# -*- coding: utf-8 -*-
"""MTFD fold-1 pilot: fine-tune a MUSIQ student end-to-end with multi-teacher feature distillation.

Teachers: fine-tuned TOPIQ-NR / MUSIQ / NIMA on fold-1 outer-train split.
Student: MUSIQ fine-tuned on target crops; loss = human-MSE + lambda_feat * feature MSE
to frozen teacher penultimate embeddings via projection heads.
Baseline student: same training without feature loss (lambda_feat=0).
"""
from __future__ import annotations
import argparse, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _env  # noqa: F401

import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn

import run_finetune_baselines as rfb
import run_ttnsd_pilot as tt

BASE = HERE.parent
OUT = BASE / "results" / "mtfd_pilot"
OUT.mkdir(parents=True, exist_ok=True)
TEACHERS = ["topiq_nr", "musiq", "nima"]
EMB_DIMS = {"topiq_nr": 256, "musiq": 384, "nima": 1536}


def extract_teacher_features(net, model_name, df, stats, device, bs=8):
    size = stats["size"]
    ds = rfb.H420Images(df.reset_index(drop=True), size)
    net.eval()
    buf = []
    if model_name == "topiq_nr":
        handle = net.score_linear[0].register_forward_hook(lambda mod, inp, out: buf.append(inp[0].detach().cpu()))
    elif model_name == "musiq":
        handle = net.head.register_forward_hook(lambda mod, inp, out: buf.append(inp[0].detach().cpu()))
    elif model_name == "nima":
        handle = net.classifier[2].register_forward_hook(lambda mod, inp, out: buf.append(inp[0].detach().cpu()))
    else:
        raise ValueError(model_name)
    try:
        with torch.no_grad():
            for i in range(0, len(ds), bs):
                x = ds.images[i:i + bs].to(device)
                out = net(x) if model_name == "musiq" else net(x)
        feats = torch.cat(buf, 0).numpy().astype(np.float32)
    finally:
        handle.remove()
    assert feats.shape[0] == len(df)
    return feats


def train_student(model_name, tr_df, te_df, teacher_feats, args, device, seed, use_feat):
    rfb.set_seed(seed)
    size = rfb.MODEL_IMAGES[model_name][1]
    tr_ds = rfb.H420Images(tr_df.reset_index(drop=True), size)
    te_ds = rfb.H420Images(te_df.reset_index(drop=True), size)
    net = rfb.build_net(model_name, device)
    # zero-shot output stats (same convention as rfb fine-tune)
    net.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(tr_ds), args.eval_bs):
            x = tr_ds.images[i:i + args.eval_bs].to(device)
            out = net(x)
            zs.append(out.reshape(-1).detach().cpu())
    zs = torch.cat(zs).numpy().astype(float)
    p_mu, p_sd = float(np.mean(zs)), float(np.std(zs) + 1e-8)
    y_tr = tr_ds.labels.astype(float)
    y_mu, y_sd = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-8)

    # teacher feature targets standardized on training rows, placed on GPU
    tf_gpu = {}
    if use_feat:
        for m in TEACHERS:
            X = teacher_feats[m]  # [420, D] aligned to df order? we will pass only train/test slices
            mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-6
            tf_gpu[m] = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)

    proj = None
    if use_feat:
        # student embedding projected to each teacher feature dimension
        student_dim = EMB_DIMS[model_name] if model_name in EMB_DIMS else 384
        proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(student_dim, 64), nn.GELU(),
                                               nn.Linear(64, EMB_DIMS[m])) for m in TEACHERS}).to(device)

    opt = rfb.make_optimizer(model_name, net, args.lr_backbone, args.lr_head, args.weight_decay)
    if proj is not None:
        # add projection parameters to the existing head group (keeps optimizer defaults)
        opt.param_groups[1]["params"].extend(list(proj.parameters()))

    loss_fn = nn.MSELoss()
    bs = args.batch_size if model_name != "musiq" else args.musiq_batch_size
    rng = np.random.RandomState(seed + 1000)
    for ep in range(args.epochs):
        net.train()
        if proj is not None:
            proj.train()
        order = rng.permutation(len(tr_ds))
        total = 0.0; nb = 0; t0 = time.time()
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            x = tr_ds.images[idx].to(device)
            y = (tr_ds.labels[idx].astype(float) - y_mu) / y_sd
            y = torch.tensor(y, dtype=torch.float32, device=device)
            if args.flip and random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            buf = []
            handle = None
            if use_feat and model_name == "musiq":
                handle = net.head.register_forward_hook(lambda mod, inp, out: buf.append(inp[0]))
            try:
                out = rfb.forward_scalar(model_name, net, x, training=True)
            finally:
                if handle is not None:
                    handle.remove()
            pred = (out - p_mu) / p_sd
            loss = loss_fn(pred, y)
            if use_feat:
                emb = buf[0]
                f_loss = 0.0
                for m in TEACHERS:
                    f_loss = f_loss + loss_fn(proj[m](emb), tf_gpu[m][idx])
                f_loss = f_loss / len(TEACHERS)
                loss = loss + args.lambda_feat * f_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + (list(proj.parameters()) if proj is not None else []), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(idx); nb += len(idx)
        print(f"  [student {model_name} use_feat={use_feat}] ep {ep+1}/{args.epochs} loss={total/max(nb,1):.4f} {time.time()-t0:.1f}s", flush=True)

    # evaluate on test fold
    net.eval()
    vals = []
    with torch.no_grad():
        for i in range(0, len(te_ds), args.eval_bs):
            x = te_ds.images[i:i + args.eval_bs].to(device)
            out = net(x)
            vals.append(out.reshape(-1).detach().cpu())
    v = torch.cat(vals).numpy().astype(float)
    pred_mos = ((v - p_mu) / p_sd) * y_sd + y_mu
    m = rfb.metrics(pred_mos, te_df["mos_primary"].values.astype(float))
    return pred_mos, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--musiq_batch_size", type=int, default=2)
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--lr_backbone", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--lambda_feat", type=float, default=0.05)
    ap.add_argument("--student", default="musiq")
    ap.add_argument("--flip", action="store_true", default=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    df = rfb.load_table().reset_index(drop=True)
    tr_df = df[df["fold"] != args.fold].reset_index(drop=True)
    te_df = df[df["fold"] == args.fold].reset_index(drop=True)

    # 1) train three teachers on outer-train and extract embeddings for all H420 rows
    teacher_feats_all = {}
    for m in TEACHERS:
        print(f"\n=== train teacher {m} on outer-train ({len(tr_df)}) ===", flush=True)
        net, stats = tt.train_teacher(m, tr_df, args, device, seed=args.seed + args.fold)
        # extract for all df rows (order matches df); split by indices
        feats = extract_teacher_features(net, m, df, stats, device, bs=args.eval_bs if m != "musiq" else 2)
        teacher_feats_all[m] = feats
        # target-view test metric from teacher (sanity)
        preds_te, _ = tt.predict_views(net, m, te_df, stats, args, device)
        mm = rfb.metrics(preds_te[:, 0], te_df["mos_primary"].values)
        print(f"  teacher {m} target-view TEST SRCC={mm['srcc']:.4f}", flush=True)
        del net
        torch.cuda.empty_cache()
    # slice teacher features to train/test in same order as tr_df/te_df
    tr_idx = np.where(df["fold"].values != args.fold)[0]
    te_idx = np.where(df["fold"].values == args.fold)[0]
    tf_tr = {m: teacher_feats_all[m][tr_idx] for m in TEACHERS}
    np.savez_compressed(OUT / f"teacher_features_fold{args.fold}.npz",
                        **{f"{m}_tr": tf_tr[m] for m in TEACHERS},
                        **{f"{m}_te": teacher_feats_all[m][te_idx] for m in TEACHERS})

    # 2) student baseline and feature-distillation student
    results = []
    preds_store = {"patch_id": te_df["patch_id"].values, "y_true": te_df["mos_primary"].values}
    for use_feat in [False, True]:
        print(f"\n=== student {args.student} use_feat={use_feat} ===", flush=True)
        pred, m = train_student(args.student, tr_df, te_df, tf_tr, args, device,
                                seed=args.seed + args.fold + (0 if not use_feat else 500),
                                use_feat=use_feat)
        print("  metrics:", {k: round(v, 4) for k, v in m.items()}, flush=True)
        results.append({"student": args.student, "use_feat": use_feat,
                        "lambda_feat": args.lambda_feat if use_feat else 0.0, **m})
        preds_store["feat" if use_feat else "base"] = pred
    pd.DataFrame(results).to_csv(OUT / f"mtfd_pilot_metrics_fold{args.fold}.csv", index=False,
                                 encoding="utf-8-sig")
    pd.DataFrame(preds_store).to_csv(OUT / f"mtfd_pilot_predictions_fold{args.fold}.csv", index=False,
                                     encoding="utf-8-sig")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
