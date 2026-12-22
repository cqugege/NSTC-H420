# -*- coding: utf-8 -*-
"""Cross-keyword-group (domain-proxy) transfer experiments on H420.

Predefined main summaries:
  - LODO: train on 11 sub-domains, test on the held-out sub-domain.
  - k = 1, 2, 4, 8, 11: all train-domain subsets of size k, test on all
    remaining sub-domains pooled; summary mean/SD across subsets.
  - 12x12 single-source -> single-target transfer matrix (NSTC and
    target-only Ridge), diagonal = within-domain 5-fold OOF.
  - Per-domain human split-half reliability (A ratings and B BWS).
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "domain_transfer"
RES.mkdir(parents=True, exist_ok=True)
FEAT_PATH = ROOT / "data" / "nested_teacher_features_420.csv"
HUMAN_PATH = ROOT / "data" / "human_mos_aligned_420.csv"
HUMAN_RAW = ROOT / "data" / "human_ratings"

TEACHERS = ["brisque", "niqe", "nrqm", "pi", "clipiqa+", "maniqa",
            "nima", "paq2piq", "cnniqa", "dbcnn", "musiq"]
POLARITY = {"brisque": -1, "niqe": -1, "nrqm": 1, "pi": -1, "clipiqa+": 1,
            "maniqa": 1, "nima": 1, "paq2piq": 1, "cnniqa": 1, "dbcnn": 1,
            "musiq": 1}
ALPHAS = np.logspace(-3, 3, 25)
KS = [1, 2, 4, 8, 11]
SEED = 20261222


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


def prep_fold(X, tr):
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med)
    mu = Xf[tr].mean(0)
    sd = Xf[tr].std(0) + 1e-8
    return (Xf - mu) / sd


def feature_matrices(feat):
    def M(prefix):
        return np.column_stack([
            POLARITY[m] * feat[f"{prefix}_{m}"].astype(float).values
            for m in TEACHERS])
    return {"min": M("min"), "max": M("max"), "slope": M("slope"),
            "rstd": M("resid_std"), "r2": M("r2")}


def make_model_arrays(M):
    return {
        "nstc_full": np.column_stack([M["min"], M["max"], M["slope"], M["rstd"], M["r2"]]),
        "ridge_target": np.column_stack([M["min"]]),
    }


def prep_blocks(M, tr):
    return {k: prep_fold(v, tr) for k, v in M.items()}


def model_X(Z, name):
    if name == "nstc_full":
        return np.column_stack([Z["min"], Z["max"], Z["slope"], Z["rstd"], Z["r2"]])
    if name == "ridge_target":
        return Z["min"]
    raise ValueError(name)


def fit_predict(M, y, tr, te, name):
    Z = prep_blocks(M, tr)
    X = model_X(Z, name)
    mdl = RidgeCV(alphas=ALPHAS)
    mdl.fit(X[tr], y[tr])
    return mdl.predict(X[te])


def domain_split_metrics(feat, M, y, domains, train_domains, models):
    tr = feat["domain"].isin(train_domains).values
    te = ~tr
    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()),
           "train_domains": "|".join(sorted(train_domains))}
    for name in models:
        pred = fit_predict(M, y, tr, te, name)
        mm = metrics(pred, y[te])
        for metric in ("srcc", "plcc", "krcc", "mae"):
            out[f"{name}_{metric}"] = mm[metric]
    return out


def subset_summary(feat, M, y, domains, k, models):
    rows = []
    combos = list(itertools.combinations(domains, k))
    for idx, S in enumerate(combos):
        rows.append(domain_split_metrics(feat, M, y, domains, list(S), models))
        if (idx + 1) % 200 == 0:
            print(f"  k={k} {idx+1}/{len(combos)}", flush=True)
    df = pd.DataFrame(rows)
    df.insert(0, "k", k)
    return df


def within_domain_oof(feat, M, y, domain, model, folds):
    idx = np.where(feat["domain"].values == domain)[0]
    preds = np.full(len(idx), np.nan)
    for fold in sorted(np.unique(folds[idx])):
        sub = idx[folds[idx] == fold]
        tr = np.ones(len(y), dtype=bool)
        tr[idx[folds[idx] == fold]] = False
        # fit only on training rows inside this domain
        tr_local = idx[folds[idx] != fold]
        Z = prep_blocks(M, tr_local)
        X = model_X(Z, model)
        mdl = RidgeCV(alphas=ALPHAS)
        mdl.fit(X[tr_local], y[tr_local])
        preds[folds[idx] == fold] = mdl.predict(X[sub])
    return preds, y[idx]


def single_domain_matrix(feat, M, y, domains, models):
    """12x12 matrix: off-diagonal train on source domain, test on target;
    diagonal within-domain 5-fold OOF using fixed global folds."""
    mats = {}
    folds = feat["fold"].astype(int).values
    for name in models:
        mat = np.full((len(domains), len(domains)), np.nan)
        pred_all = np.full(len(y), np.nan)
        for i, src in enumerate(domains):
            tr = (feat["domain"].values == src)
            Z = prep_blocks(M, tr)
            X = model_X(Z, name)
            mdl = RidgeCV(alphas=ALPHAS)
            mdl.fit(X[tr], y[tr])
            for j, tgt in enumerate(domains):
                if i == j:
                    continue
                te = feat["domain"].values == tgt
                pred = mdl.predict(X[te])
                mat[i, j] = metrics(pred, y[te])["srcc"]
        # diagonal: within-domain 5-fold OOF
        for j, tgt in enumerate(domains):
            p, yy = within_domain_oof(feat, M, y, tgt, name, folds)
            mat[j, j] = metrics(p, yy)["srcc"]
        mats[name] = pd.DataFrame(mat, index=domains, columns=domains)
    return mats


def split_half_reliability(ratings, item_col, rater_col, value_col=None,
                           n_splits=200, seed=SEED):
    """Spearman-Brown split-half reliability across raters.

    ratings: long table with item, rater and either a value column or
    'is_best'/'is_worst' (BWS). Items with no observations in either half
    are skipped for that split.
    """
    rng = np.random.RandomState(seed)
    items = np.array(sorted(ratings[item_col].unique()))
    raters = np.array(sorted(ratings[rater_col].unique()))
    if value_col is None:
        # net BWS score per rater-item: best - worst
        ratings = ratings.copy()
        ratings["_val"] = ratings["is_best"].astype(float) - ratings["is_worst"].astype(float)
        value_col = "_val"
    mat = ratings.groupby([rater_col, item_col])[value_col].mean().unstack()
    mat = mat.reindex(columns=items)
    vals = []
    for _ in range(n_splits):
        perm = rng.permutation(len(raters))
        half = len(raters) // 2
        r1 = raters[perm[:half]]
        r2 = raters[perm[half:2 * half]]
        a = mat.loc[mat.index.isin(r1)].mean(axis=0, skipna=True)
        b = mat.loc[mat.index.isin(r2)].mean(axis=0, skipna=True)
        ok = a.notna() & b.notna()
        if ok.sum() < 8:
            continue
        r = spearmanr(a[ok], b[ok]).statistic
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return np.nan, np.nan
    r = float(np.mean(vals))
    sb = 2 * r / (1 + r) if (1 + r) > 0 else np.nan
    return r, float(sb)


def domain_reliability(human, n_splits=100):
    a = pd.read_csv(HUMAN_RAW / "ratings_5level_unique.csv")
    b = pd.read_csv(HUMAN_RAW / "bws_long_unique.csv")
    dom_map = human.set_index("patch_id")["domain"].to_dict()
    a["domain"] = a["patch_id"].map(dom_map)
    b["domain"] = b["patch_id"].map(dom_map)
    a = a[a["domain"].notna()]
    b = b[b["domain"].notna()]
    rows = []
    for dom in sorted(human["domain"].unique()):
        ra, sba = split_half_reliability(a[a["domain"] == dom], "patch_id",
                                         "respondent_id", "rating",
                                         n_splits=n_splits)
        rb, sbb = split_half_reliability(b[b["domain"] == dom], "patch_id",
                                         "respondent_id", None,
                                         n_splits=n_splits)
        rows.append({"domain": dom, "n": int((human["domain"] == dom).sum()),
                     "n_A_ratings": int((a["domain"] == dom).sum()),
                     "A_split_half": ra, "A_spearman_brown": sba,
                     "B_split_half": rb, "B_spearman_brown": sbb})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    feat = pd.read_csv(FEAT_PATH)
    human = pd.read_csv(HUMAN_PATH)
    assert len(feat) == 420 and len(human) == 420
    y = feat["mos"].astype(float).values
    domains = sorted(feat["domain"].unique().tolist())
    print("domains", domains, flush=True)
    M = feature_matrices(feat)
    models = ["nstc_full", "ridge_target"]

    # 1) selected-k subset summaries
    parts = []
    for k in KS:
        print(f"subset summary k={k}", flush=True)
        parts.append(subset_summary(feat, M, y, domains, k, models))
    all_sub = pd.concat(parts, ignore_index=True)
    all_sub.to_csv(RES / "domain_transfer_selected_k_subsets.csv", index=False,
                   encoding="utf-8-sig")
    summ = (all_sub.groupby("k")
            .agg(n_subsets=("nstc_full_srcc", "size"),
                 n_train=("n_train", "mean"), n_test=("n_test", "mean"),
                 nstc_srcc_mean=("nstc_full_srcc", "mean"),
                 nstc_srcc_sd=("nstc_full_srcc", "std"),
                 nstc_srcc_min=("nstc_full_srcc", "min"),
                 nstc_srcc_median=("nstc_full_srcc", "median"),
                 nstc_srcc_q25=("nstc_full_srcc", lambda x: x.quantile(0.25)),
                 nstc_srcc_q75=("nstc_full_srcc", lambda x: x.quantile(0.75)),
                 nstc_srcc_max=("nstc_full_srcc", "max"),
                 ridge_srcc_mean=("ridge_target_srcc", "mean"),
                 ridge_srcc_sd=("ridge_target_srcc", "std"),
                 nstc_plcc_mean=("nstc_full_plcc", "mean"),
                 ridge_plcc_mean=("ridge_target_plcc", "mean"),
                 nstc_krcc_mean=("nstc_full_krcc", "mean"),
                 ridge_krcc_mean=("ridge_target_krcc", "mean"),
                 nstc_mae_mean=("nstc_full_mae", "mean"),
                 ridge_mae_mean=("ridge_target_mae", "mean"))
            .reset_index())
    summ.to_csv(RES / "domain_transfer_selected_k_summary.csv", index=False,
                encoding="utf-8-sig")
    print(summ.round(3).to_string(index=False), flush=True)

    # 2) LODO details (k=11 subsets)
    lodo = all_sub[all_sub["k"] == 11].copy()
    lodo.to_csv(RES / "lodo_12folds.csv", index=False, encoding="utf-8-sig")

    # 3) 12x12 single-domain transfer matrices
    print("single-domain transfer matrix", flush=True)
    mats = single_domain_matrix(feat, M, y, domains, models)
    for name, mat in mats.items():
        mat.to_csv(RES / f"domain_transfer_matrix_{name}.csv", encoding="utf-8-sig")
        # summary of rows/columns
        arr = mat.values
        off = arr[~np.eye(len(domains), dtype=bool)]
        print(name, "off-diag mean", np.nanmean(off), "diag mean", np.nanmean(np.diag(arr)),
              flush=True)

    # 4) easiest/hardest source/target from matrix (target-only Ridge & NSTC)
    rows = []
    for name, mat in mats.items():
        masked = mat.copy()
        for d in domains:
            masked.loc[d, d] = np.nan
        col_mean = masked.mean(axis=0)
        row_mean = masked.mean(axis=1)
        for d in domains:
            rows.append({"model": name, "domain": d,
                         "target_mean_srcc": float(col_mean[d]),
                         "source_mean_srcc": float(row_mean[d]),
                         "within_domain_srcc": float(mat.loc[d, d])})
    dom_rank = pd.DataFrame(rows)
    dom_rank.to_csv(RES / "domain_transfer_domain_ranking.csv", index=False,
                    encoding="utf-8-sig")
    for name in models:
        sub = dom_rank[dom_rank["model"] == name]
        print("\n", name, "easiest target:",
              sub.sort_values("target_mean_srcc", ascending=False)
              [["domain", "target_mean_srcc"]].head(3).to_dict("records"))
        print(name, "hardest target:",
              sub.sort_values("target_mean_srcc")
              [["domain", "target_mean_srcc"]].head(3).to_dict("records"))
        print(name, "best source:",
              sub.sort_values("source_mean_srcc", ascending=False)
              [["domain", "source_mean_srcc"]].head(3).to_dict("records"))
        print(name, "worst source:",
              sub.sort_values("source_mean_srcc")
              [["domain", "source_mean_srcc"]].head(3).to_dict("records"))

    # best/worst individual pairs
    pairs = []
    for name, mat in mats.items():
        for i, src in enumerate(domains):
            for j, tgt in enumerate(domains):
                if i == j:
                    continue
                pairs.append({"model": name, "source": src, "target": tgt,
                              "srcc": float(mat.loc[src, tgt])})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(RES / "domain_transfer_pairs.csv", index=False, encoding="utf-8-sig")
    for name in models:
        p = pairs[pairs["model"] == name].sort_values("srcc", ascending=False)
        print("\n", name, "top pairs\n", p.head(5).to_string(index=False))
        print(name, "bottom pairs\n", p.tail(5).to_string(index=False))

    # 5) per-domain human reliability
    print("domain reliability...", flush=True)
    rel = domain_reliability(human, n_splits=100)
    rel.to_csv(RES / "domain_reliability.csv", index=False, encoding="utf-8-sig")
    print(rel.round(3).to_string(index=False), flush=True)

    meta = {"domains": domains, "k_list": KS, "n_features_nstc": 55,
            "seed": SEED, "elapsed_sec": float(time.time() - t0)}
    (RES / "domain_transfer_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
