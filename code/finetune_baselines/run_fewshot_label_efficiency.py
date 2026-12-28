# -*- coding: utf-8 -*-
"""Few-shot label-efficiency comparison: NSTC / target-only Ridge vs fine-tuned TOPIQ-NR / MUSIQ.

Label fractions are relative to the 420-image H420 corpus: 10% = 42 labels,
25% = 105 labels per fold training set. Test folds are always the full fixed
84-image held-out fold. A single domain-stratified subset per fold is used
for all methods so that label budgets and test folds are identical.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _env  # noqa: F401

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

import run_finetune_baselines as rfb

BASE = HERE.parent
DATA = BASE / "data"
RESULTS = BASE / "results" / "fewshot"
RESULTS.mkdir(parents=True, exist_ok=True)
V4 = Path(r"D:\2026_04_13_output_iqa\2026-08-03-paper-writing\双头策略--第三次修订\2026-11-25-version-four")
FEAT_PATH = V4 / "2026-12-20_目标局部质量评价修订" / "results" / "nested_teacher_features_420.csv"
TEACHERS = ["brisque", "niqe", "nrqm", "pi", "clipiqa+", "maniqa",
            "nima", "paq2piq", "cnniqa", "dbcnn", "musiq"]
POL = {"brisque": -1, "niqe": -1, "nrqm": 1, "pi": -1, "clipiqa+": 1,
       "maniqa": 1, "nima": 1, "paq2piq": 1, "cnniqa": 1, "dbcnn": 1, "musiq": 1}
ALPHAS = np.logspace(-3, 3, 25)


def sample_subset(df_fold_train: pd.DataFrame, fraction: float, seed: int):
    """Domain-stratified subset with a fixed total count (fraction * 420)."""
    n_target = int(round(420 * fraction))
    n_target = min(n_target, len(df_fold_train))
    rng = np.random.RandomState(seed)
    chosen = []
    domains = sorted(df_fold_train["domain"].unique())
    for d in domains:
        g = df_fold_train[df_fold_train["domain"] == d]
        k = max(1, int(round(len(g) * n_target / len(df_fold_train))))
        k = min(k, len(g))
        idx = rng.choice(g.index.values, size=k, replace=False)
        chosen.extend(idx.tolist())
    chosen = set(chosen)
    all_idx = df_fold_train.index.values.tolist()
    if len(chosen) < n_target:
        rest = [i for i in all_idx if i not in chosen]
        rng.shuffle(rest)
        chosen.update(rest[:n_target - len(chosen)])
    elif len(chosen) > n_target:
        chosen = list(chosen)
        rng.shuffle(chosen)
        chosen = set(chosen[:n_target])
    return sorted(chosen)


def make_manifest(df: pd.DataFrame, fractions, seed: int):
    rows = []
    for frac in fractions:
        for fold in range(5):
            tr = df[df["fold"] != fold]
            idx = sample_subset(tr, frac, seed + fold + int(round(frac * 1000)))
            for i in idx:
                rows.append({"fraction": frac, "fold": fold, "patch_id": df.loc[i, "patch_id"]})
    return pd.DataFrame(rows)


def feature_matrices():
    feat = pd.read_csv(FEAT_PATH)
    def M(pre):
        return np.column_stack([POL[m] * feat[f"{pre}_{m}"].astype(float).values for m in TEACHERS])
    return feat, {"min": M("min"), "max": M("max"), "slope": M("slope"),
                  "rstd": M("resid_std"), "r2": M("r2")}


def prep(X, tr):
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0)
    Xf = np.where(np.isfinite(X), X, med)
    return (Xf - Xf[tr].mean(0)) / (Xf[tr].std(0) + 1e-8)


def run_nstc_fraction(manifest, fraction, feat, blocks):
    y = feat["mos"].astype(float).values
    folds = feat["fold"].astype(int).values
    # align manifest patch_id to feat index
    pids = feat["patch_id"].values
    preds_55 = np.full(len(feat), np.nan)
    preds_11 = np.full(len(feat), np.nan)
    fold_rows = []
    for fold in range(5):
        te = folds == fold
        tr = ~te
        labeled = set(manifest[(manifest.fraction == fraction) & (manifest.fold == fold)]["patch_id"])
        lab_mask = np.array([p in labeled for p in pids]) & tr
        Z = {k: prep(v, lab_mask) for k, v in blocks.items()}
        X55 = np.column_stack([Z["min"], Z["max"], Z["slope"], Z["rstd"], Z["r2"]])
        X11 = Z["min"]
        for X, arr in [(X55, preds_55), (X11, preds_11)]:
            mdl = RidgeCV(alphas=ALPHAS).fit(X[lab_mask], y[lab_mask])
            arr[te] = mdl.predict(X[te])
        fold_rows.append({"fraction": fraction, "fold": fold, "n_label": int(lab_mask.sum())})
    out = pd.DataFrame({"patch_id": feat["patch_id"], "fold": folds, "y_true": y,
                        "nstc": preds_55, "ridge_target": preds_11})
    return out, pd.DataFrame(fold_rows)


def compute_metrics(pred, y):
    return rfb.metrics(np.asarray(pred), np.asarray(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.10, 0.25])
    ap.add_argument("--subset_seed", type=int, default=20261222)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--musiq_batch_size", type=int, default=2)
    ap.add_argument("--models", nargs="+", default=["topiq_nr", "musiq"])
    ap.add_argument("--no_finetune", action="store_true")
    args = ap.parse_args()

    device = "cuda" if rfb.torch.cuda.is_available() else "cpu"
    df = rfb.load_table()
    manifest = make_manifest(df, args.fractions, args.subset_seed)
    manifest.to_csv(RESULTS / "fewshot_label_manifest.csv", index=False, encoding="utf-8-sig")
    print("manifest rows", len(manifest), flush=True)

    # ---------------- NSTC / Ridge ----------------
    feat, blocks = feature_matrices()
    # make sure patch_id order matches df; feat has fold/mos
    feat = feat.merge(df[["patch_id", "fold"]], on="patch_id", how="left", suffixes=("", "_df"))
    if "fold_df" in feat.columns:
        feat["fold"] = feat["fold_df"]
    nstc_summary = []
    for frac in args.fractions:
        out, frows = run_nstc_fraction(manifest, frac, feat, blocks)
        out.to_csv(RESULTS / f"fewshot_nstc_ridge_frac{int(round(frac*100))}_sub{args.subset_seed}.csv",
                   index=False, encoding="utf-8-sig")
        y = out["y_true"].values
        for col in ["nstc", "ridge_target"]:
            m = compute_metrics(out[col].values, y)
            # per-fold SRCC
            fs = []
            for fold in range(5):
                sub = out[out["fold"] == fold]
                fs.append(abs(spearmanr(sub[col], sub["y_true"]).statistic))
            nstc_summary.append({"model": col, "fraction": frac,
                                 "n_label_per_fold": int(frows["n_label"].mean()),
                                 **m,
                                 "fold_srcc_mean": float(np.mean(fs)),
                                 "fold_srcc_sd": float(np.std(fs, ddof=1)),
                                 "fold_srcc_min": float(np.min(fs)),
                                 "fold_srcc_max": float(np.max(fs))})
            print(f"frac={frac:.2f} {col}: SRCC={m['srcc']:.4f} foldSD={np.std(fs, ddof=1):.4f}", flush=True)

    # ---------------- Fine-tuned models on same subsets ----------------
    if not args.no_finetune:
        # build a lightweight args namespace compatible with rfb.train_one_fold
        class A: pass
        ra = A()
        ra.seed = args.subset_seed
        ra.epochs = args.epochs
        ra.batch_size = args.batch_size
        ra.musiq_batch_size = args.musiq_batch_size
        ra.eval_bs = 8
        ra.lr_backbone = 2e-5
        ra.lr_head = 2e-4
        ra.weight_decay = 1e-4
        ra.flip = True

        for frac in args.fractions:
            for model_name in args.models:
                parts = []
                for fold in range(5):
                    te_df = df[df["fold"] == fold].reset_index(drop=True)
                    lab_ids = set(manifest[(manifest.fraction == frac) &
                                           (manifest.fold == fold)]["patch_id"])
                    tr_lab = df[(df["fold"] != fold) & df["patch_id"].isin(lab_ids)].reset_index(drop=True)
                    df_use = pd.concat([tr_lab, te_df], ignore_index=True)
                    # rfb.train_one_fold selects tr = fold != fold, te = fold == fold;
                    # ensure no unlabeled rows are present in df_use
                    print(f"frac={frac:.2f} {model_name} fold={fold} n_label={len(tr_lab)}", flush=True)
                    part, m = rfb.train_one_fold(df_use, model_name, fold, ra, device)
                    part["fraction"] = frac
                    part["subset_seed"] = args.subset_seed
                    parts.append(part)
                oof = pd.concat(parts, ignore_index=True).sort_values("patch_id")
                oof.to_csv(RESULTS / f"fewshot_{model_name}_frac{int(round(frac*100))}_sub{args.subset_seed}.csv",
                           index=False, encoding="utf-8-sig")
                y = oof["mos_primary"].values
                m = compute_metrics(oof["pred"].values, y)
                fs = []
                for fold in range(5):
                    sub = oof[oof["fold"] == fold]
                    fs.append(abs(spearmanr(sub["pred"], sub["mos_primary"]).statistic))
                nstc_summary.append({"model": model_name, "fraction": frac,
                                     "n_label_per_fold": int(round(420 * frac)),
                                     **m,
                                     "fold_srcc_mean": float(np.mean(fs)),
                                     "fold_srcc_sd": float(np.std(fs, ddof=1)),
                                     "fold_srcc_min": float(np.min(fs)),
                                     "fold_srcc_max": float(np.max(fs))})
                print(f"frac={frac:.2f} {model_name}: SRCC={m['srcc']:.4f} "
                      f"foldSD={np.std(fs, ddof=1):.4f}", flush=True)

    summ = pd.DataFrame(nstc_summary)
    summ.to_csv(RESULTS / "fewshot_summary.csv", index=False, encoding="utf-8-sig")
    print("\nSUMMARY:\n", summ.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
