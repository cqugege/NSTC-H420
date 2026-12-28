# -*- coding: utf-8 -*-
"""TT-NSD fold-1 pilot.

Teachers: fine-tuned TOPIQ-NR, MUSIQ, NIMA on fold-1 outer-train split.
Nested views: target crop (a=1), center-expanded context (a=0.5), whole image.
Outer-train teacher features are cross-fitted with two domain-stratified halves;
outer-test features use the full outer-train teachers.
Student: Ridge residual correction anchored on MUSIQ-FT target prediction.
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _env  # noqa: F401

import numpy as np, pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
import torch, torch.nn as nn

import run_finetune_baselines as rfb

BASE = HERE.parent
DATA = BASE / "data"
OUT = BASE / "results" / "ttnsd_pilot"
OUT.mkdir(parents=True, exist_ok=True)
SRC_DIR = Path(r"D:\cqu_test_trian_images\cqu_trains\data\images")
TEACHERS = ["topiq_nr", "musiq", "nima"]


def source_path(image_name: str) -> Path:
    p = SRC_DIR / image_name
    if p.exists():
        return p
    for ext in (".jpg", ".jpeg", ".png"):
        q = SRC_DIR / (Path(image_name).stem + ext)
        if q.exists():
            return q
    raise FileNotFoundError(image_name)


def make_boxes(row, W, H):
    x1, y1, x2, y2 = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = x2 - x1, y2 - y1
    # context: area fraction 0.5 => linear scale sqrt(2)
    s = np.sqrt(2.0)
    nw, nh = w * s, h * s
    nx1 = max(0.0, min(cx - nw / 2, W - 1)); nx2 = max(nx1 + 2, min(cx + nw / 2, W))
    ny1 = max(0.0, min(cy - nh / 2, H - 1)); ny2 = max(ny1 + 2, min(cy + nh / 2, H))
    return [(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            (int(round(nx1)), int(round(ny1)), int(round(nx2)), int(round(ny2))),
            (0, 0, int(W), int(H))]


def view_cache(df, size):
    allv = []
    deltas = []
    for _, row in df.iterrows():
        # target view from selected crop; context/whole from original image
        tgt = Image.open(Path(r"D:\2026_04_13_output_iqa\patch_images\精选") / f"{row['patch_id']}.jpg").convert("RGB")
        src = Image.open(source_path(row["image"])).convert("RGB")
        W, H = src.size
        boxes = make_boxes(row, W, H)
        views = []
        for k, box in enumerate(boxes):
            im = tgt if k == 0 else src.crop(box)
            im = im.resize((size, size), Image.BICUBIC)
            views.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1))
        allv.append(torch.stack(views, 0))
        bbox_area = max(1.0, (float(row["x2"]) - float(row["x1"])) * (float(row["y2"]) - float(row["y1"])))
        whole_a = min(1.0, bbox_area / (W * H))
        deltas.append(np.array([0.0, 0.5, 1.0 - whole_a], dtype=float))
    return torch.stack(allv, 0), np.stack(deltas, 0)


def train_teacher(model_name, tr_df, args, device, seed):
    rfb.set_seed(seed)
    size = rfb.MODEL_IMAGES[model_name][1]
    ds = rfb.H420Images(tr_df.reset_index(drop=True), size)
    net = rfb.build_net(model_name, device)
    # zero-shot stats on training targets (same convention as baseline script)
    net.eval()
    zs = []
    with torch.no_grad():
        for i in range(0, len(ds), args.eval_bs):
            x = ds.images[i:i + args.eval_bs].to(device)
            out = net(x) if model_name == "musiq" else net(x)
            zs.append(out.reshape(-1).detach().cpu())
    zs = torch.cat(zs).numpy().astype(float)
    p_mu, p_sd = float(np.mean(zs)), float(np.std(zs) + 1e-8)
    y_tr = ds.labels.astype(float)
    y_mu, y_sd = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-8)
    opt = rfb.make_optimizer(model_name, net, args.lr_backbone, args.lr_head, args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-7)
    loss_fn = nn.MSELoss()
    bs = args.batch_size if model_name != "musiq" else args.musiq_batch_size
    rng = np.random.RandomState(seed + 1000)
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(ds))
        total = 0.0; nb = 0; t0 = time.time()
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            x = ds.images[idx].to(device)
            y = (ds.labels[idx].astype(float) - y_mu) / y_sd
            y = torch.tensor(y, dtype=torch.float32, device=device)
            if args.flip and random.random() < 0.5:
                x = torch.flip(x, dims=[3])
            out = rfb.forward_scalar(model_name, net, x, training=True)
            pred = (out - p_mu) / p_sd
            loss = loss_fn(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(idx); nb += len(idx)
        sched.step()
        print(f"  [{model_name}] train {len(ds)} ep {ep+1}/{args.epochs} loss={total/max(nb,1):.4f} {time.time()-t0:.1f}s", flush=True)
    net.eval()
    return net, {"p_mu": p_mu, "p_sd": p_sd, "y_mu": y_mu, "y_sd": y_sd, "size": size}


def predict_views(net, model_name, df, stats, args, device):
    cache, deltas = view_cache(df, stats["size"])
    K = cache.shape[1]
    preds = np.full((len(df), K), np.nan)
    with torch.no_grad():
        for k in range(K):
            vals = []
            for i in range(0, len(df), args.eval_bs):
                x = cache[i:i + args.eval_bs, k].float().div(255.0).to(device)
                out = net(x) if model_name == "musiq" else net(x)
                vals.append(out.reshape(-1).detach().cpu())
            v = torch.cat(vals).numpy().astype(float)
            preds[:, k] = ((v - stats["p_mu"]) / stats["p_sd"]) * stats["y_sd"] + stats["y_mu"]
    return preds, deltas


def build_features(df, pred_by_model, deltas):
    """pred_by_model: model -> [N,K] MOS-scale predictions; deltas [N,K]."""
    out = {}
    anchor = pred_by_model["musiq"][:, 0]
    feats = []
    names = []
    for t in TEACHERS:
        S = pred_by_model[t]
        t0 = S[:, 0]
        # center each row's delta for slope fit; slope of S vs delta (δ increases outward)
        x = deltas
        xm = x.mean(axis=1, keepdims=True); sm = S.mean(axis=1, keepdims=True)
        num = ((x - xm) * (S - sm)).sum(axis=1)
        den = ((x - xm) ** 2).sum(axis=1) + 1e-8
        slope = num / den
        intercept = sm[:, 0] - slope * xm[:, 0]
        fit = intercept[:, None] + slope[:, None] * x
        resid = np.sqrt(((S - fit) ** 2).mean(axis=1) + 1e-8)
        ss_tot = ((S - sm) ** 2).sum(axis=1) + 1e-8
        r2 = 1.0 - ((S - fit) ** 2).sum(axis=1) / ss_tot
        diff_tb = S[:, 0] - S[:, -1]
        diff_ctx = S[:, 0] - S[:, 1]
        for nm, v in [(f"{t}_t0", t0), (f"{t}_slope", slope), (f"{t}_resid", resid),
                      (f"{t}_r2", r2), (f"{t}_diff_tb", diff_tb), (f"{t}_diff_ctx", diff_ctx)]:
            feats.append(v); names.append(nm)
    # relative differences to MUSIQ anchor
    feats.append(pred_by_model["topiq_nr"][:, 0] - anchor); names.append("topiq_minus_anchor")
    feats.append(pred_by_model["nima"][:, 0] - anchor); names.append("nima_minus_anchor")
    # dispersion across three teachers at target view
    T = np.stack([pred_by_model[t][:, 0] for t in TEACHERS], axis=0)
    feats.append(T.std(axis=0)); names.append("teacher_disp_target")
    X = np.column_stack(feats)
    return X, names, anchor


def split_halves(df, seed=20261222):
    rng = np.random.RandomState(seed)
    idx = []
    for d, g in df.groupby("domain"):
        g = g.sample(frac=1.0, random_state=seed + len(idx)).sort_index()
        idx.extend(g.index.tolist())
    rng.shuffle(idx)
    half = len(idx) // 2
    return df.loc[sorted(idx[:half])], df.loc[sorted(idx[half:])]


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
    ap.add_argument("--flip", action="store_true", default=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    df = rfb.load_table()
    tr_df = df[df["fold"] != args.fold].reset_index(drop=True)
    te_df = df[df["fold"] == args.fold].reset_index(drop=True)
    A, B = split_halves(tr_df, seed=args.seed)
    print("outer-train", len(tr_df), "halves", len(A), len(B), "test", len(te_df), flush=True)

    # inner cross-fitted teacher features for outer-train rows
    train_pred = {m: np.full((len(tr_df), 3), np.nan) for m in TEACHERS}
    train_deltas = np.full((len(tr_df), 3), np.nan)
    pid_to_pos = {p: i for i, p in enumerate(tr_df["patch_id"])}
    for half_idx, (train_part, pred_part) in enumerate([(A, B), (B, A)]):
        print(f"\n=== inner half {half_idx+1}: train {len(train_part)} predict {len(pred_part)} ===", flush=True)
        for m in TEACHERS:
            net, stats = train_teacher(m, train_part, args, device,
                                       seed=args.seed + args.fold + 100 * (half_idx + 1))
            preds, deltas = predict_views(net, m, pred_part, stats, args, device)
            for j, pid in enumerate(pred_part["patch_id"]):
                pos = pid_to_pos[pid]
                train_pred[m][pos] = preds[j]
                train_deltas[pos] = deltas[j]
            print(f"  {m} inner predicted {len(pred_part)} rows", flush=True)
            del net
            torch.cuda.empty_cache()

    # outer teachers -> fold-1 test features
    test_pred = {m: np.full((len(te_df), 3), np.nan) for m in TEACHERS}
    test_deltas = np.full((len(te_df), 3), np.nan)
    for m in TEACHERS:
        net, stats = train_teacher(m, tr_df, args, device, seed=args.seed + args.fold)
        preds, deltas = predict_views(net, m, te_df, stats, args, device)
        test_pred[m] = preds; test_deltas = deltas
        mm = rfb.metrics(preds[:, 0], te_df["mos_primary"].values)
        print(f"  outer {m} target-view TEST SRCC={mm['srcc']:.4f}", flush=True)
        del net
        torch.cuda.empty_cache()

    # save raw view predictions
    for split, pred, deltas, ddf in [("train", train_pred, train_deltas, tr_df),
                                     ("test", test_pred, test_deltas, te_df)]:
        arr = []
        for i, pid in enumerate(ddf["patch_id"]):
            row = {"patch_id": pid, "fold": int(args.fold), "split": split}
            for m in TEACHERS:
                for k in range(3):
                    row[f"{m}_v{k}"] = pred[m][i, k]
            for k in range(3):
                row[f"delta_v{k}"] = deltas[i, k]
            arr.append(row)
        pd.DataFrame(arr).to_csv(OUT / f"ttnsd_view_preds_{split}_fold{args.fold}.csv",
                                 index=False, encoding="utf-8-sig")

    Xtr, names, anchor_tr = build_features(tr_df, train_pred, train_deltas)
    Xte, _, anchor_te = build_features(te_df, test_pred, test_deltas)
    ytr = tr_df["mos_primary"].values.astype(float)
    yte = te_df["mos_primary"].values.astype(float)
    # residual correction: y - anchor_MUSIQ
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    rtr = ytr - anchor_tr
    mdl = RidgeCV(alphas=np.logspace(-3, 4, 30)).fit(Ztr, rtr)
    res_te = mdl.predict(Zte)
    pred_tt = anchor_te + res_te
    m_anchor = rfb.metrics(anchor_te, yte)
    m_tt = rfb.metrics(pred_tt, yte)
    print("\nANCHOR (MUSIQ-FT) fold1:", {k: round(v, 4) for k, v in m_anchor.items()}, flush=True)
    print("TT-NSD residual fold1:", {k: round(v, 4) for k, v in m_tt.items()}, flush=True)
    print("improvement SRCC:", round(m_tt["srcc"] - m_anchor["srcc"], 4), flush=True)
    pd.DataFrame([
        {"model": "anchor_musiq", **m_anchor},
        {"model": "ttnsd_residual", **m_tt},
    ]).to_csv(OUT / f"ttnsd_pilot_metrics_fold{args.fold}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"feature": names, "coef": mdl.coef_, "alpha_best": mdl.alpha_}).to_csv(
        OUT / f"ttnsd_residual_coefs_fold{args.fold}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "patch_id": te_df["patch_id"], "y_true": yte,
        "anchor": anchor_te, "ttnsd": pred_tt, "residual": res_te
    }).to_csv(OUT / f"ttnsd_pilot_predictions_fold{args.fold}.csv", index=False, encoding="utf-8-sig")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
