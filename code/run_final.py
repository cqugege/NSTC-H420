# -*- coding: utf-8 -*-
"""
Final experiment suite: target-level local quality from nested sampling,
11-teacher horizontal/vertical comparison, and the Nested-Sampling Target
Calibration (NSTC) algorithm.

All model fitting uses the fixed domain-stratified 5 folds of E3 (84 test
images per fold). Imputation, standardization, RidgeCV alpha selection and
prediction are fitted on training folds only.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
LOG = ROOT / "logs"
MOS_DIR = ROOT / "data"
CSV_DIR = Path(os.environ.get("IQA_SOURCE_CSV_DIR", str(ROOT / "data" / "source_csv")))

TEACHERS = ["brisque", "niqe", "nrqm", "pi", "clipiqa+", "maniqa",
            "nima", "paq2piq", "cnniqa", "dbcnn", "musiq"]
POLARITY = {"brisque": -1, "niqe": -1, "nrqm": 1, "pi": -1, "clipiqa+": 1,
            "maniqa": 1, "nima": 1, "paq2piq": 1, "cnniqa": 1, "dbcnn": 1,
            "musiq": 1}
TEACHER_LABEL = {"brisque": "BRISQUE", "niqe": "NIQE", "nrqm": "NRQM",
                 "pi": "PI", "clipiqa+": "CLIP-IQA+", "maniqa": "MANIQA",
                 "nima": "NIMA", "paq2piq": "PAQ-2-PiQ", "cnniqa": "CNNIQA",
                 "dbcnn": "DBCNN", "musiq": "MUSIQ"}
ALPHAS = np.logspace(-3, 3, 25)
BOOT_SEED = 20261220


# ---------------------------------------------------------------------------
# metrics and statistics
# ---------------------------------------------------------------------------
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
                "krcc": np.nan, "mae": np.nan, "pearson": np.nan}
    b1, b2 = np.percentile(target, 5), np.percentile(target, 95)
    p0 = [b1, b2, np.median(pred),
          (pred.max() - pred.min()) / 4 + 1e-6, 1.0]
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
        "pearson": float(abs(pearsonr(pred, target)[0])),
    }


def calibration_stats(pred, target):
    x = np.asarray(pred, float)
    y = np.asarray(target, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    xs = (x - x.mean()) / (x.std() + 1e-12)
    ys = (y - y.mean()) / (y.std() + 1e-12)
    b, a = np.polyfit(xs, ys, 1)
    fit = a + b * xs
    cal = y.mean() + fit * y.std()
    return {
        "std_slope": float(b),
        "r2": float(1 - np.sum((ys - fit) ** 2) /
                    max(1e-12, np.sum((ys - ys.mean()) ** 2))),
        "cal_mae": float(np.mean(np.abs(cal - y))),
        "cal_rmse": float(np.sqrt(np.mean((cal - y) ** 2))),
    }


def paired_bootstrap(a, b, y, n_boot=10000, seed=BOOT_SEED):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    y = np.asarray(y, float)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
    a, b, y = a[ok], b[ok], y[ok]
    n = len(y)
    rng = np.random.RandomState(seed)

    def d(idx):
        return (abs(spearmanr(a[idx], y[idx]).statistic) -
                abs(spearmanr(b[idx], y[idx]).statistic))

    d0 = float(d(np.arange(n)))
    ds = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        v = d(idx)
        ds[i] = v if np.isfinite(v) else 0.0
    return {
        "delta_srcc": d0,
        "ci_low": float(np.percentile(ds, 2.5)),
        "ci_high": float(np.percentile(ds, 97.5)),
        "p_gt0": float((ds > 0).mean()),
        "n": int(n),
        "n_boot": int(n_boot),
    }


def zscore_vec(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    mu = v[ok].mean()
    sd = v[ok].std() + 1e-8
    return (v - mu) / sd


# ---------------------------------------------------------------------------
# feature extraction from nested source CSV
# ---------------------------------------------------------------------------
def extract_image(image_id):
    df = pd.read_csv(CSV_DIR / image_id)
    ids = df["id"].astype(str).str.strip().str.lower()
    d = df[~ids.isin(["reg", "id"])].copy()
    d["_id"] = ids[~ids.isin(["reg", "id"])].values
    out = {}
    for key, rid in [("min", "min"), ("max", "max")]:
        row = d[d["_id"] == rid]
        for m in TEACHERS:
            out[f"{key}_{m}"] = float(row.iloc[0][m]) if len(row) and m in d.columns else np.nan
    ar = d["area_ratio"].astype(float).values
    out["n_rows"] = int(len(d))
    out["ar_min"] = float(np.nanmin(ar)) if len(ar) else np.nan
    out["ar_max"] = float(np.nanmax(ar)) if len(ar) else np.nan
    for m in TEACHERS:
        y = d[m].astype(float).values if m in d.columns else np.full(len(d), np.nan)
        ok = np.isfinite(y) & np.isfinite(ar)
        if ok.sum() < 5 or np.std(ar[ok]) < 1e-8:
            out[f"fit_ar1_{m}"] = np.nan
            out[f"slope_{m}"] = np.nan
            out[f"resid_std_{m}"] = np.nan
            out[f"r2_{m}"] = np.nan
            continue
        x, yy = ar[ok], y[ok]
        b, a = np.polyfit(x, yy, 1)
        fit = a + b * x
        out[f"fit_ar1_{m}"] = float(a + b)
        out[f"slope_{m}"] = float(b)
        out[f"resid_std_{m}"] = float(np.std(yy - fit))
        ss = np.sum((yy - yy.mean()) ** 2)
        out[f"r2_{m}"] = float(1 - np.sum((yy - fit) ** 2) / ss) if ss > 0 else np.nan
    return out


def build_features():
    hm = pd.read_csv(MOS_DIR / "human_mos_aligned_420.csv")
    folds = pd.read_csv(MOS_DIR / "e3_cv_folds_420.csv")
    hm = hm.merge(folds[["patch_id", "fold"]], on="patch_id", how="left")
    assert hm["fold"].notna().all()
    hm["fold"] = hm["fold"].astype(int)
    rows = []
    for _, r in hm.iterrows():
        rec = {"patch_id": r["patch_id"], "image_id": r["image_id"],
               "domain": r["domain"], "level": r["level"],
               "mos": float(r["mos_primary"]), "fold": int(r["fold"])}
        rec.update(extract_image(str(r["image_id"])))
        rows.append(rec)
    feat = pd.DataFrame(rows)
    assert len(feat) == 420 and feat["mos"].notna().all()
    feat.to_csv(RES / "nested_teacher_features_420.csv", index=False,
                encoding="utf-8-sig")
    return hm, feat


def feature_matrices(feat):
    def M(prefix):
        return np.column_stack([
            POLARITY[m] * feat[f"{prefix}_{m}"].astype(float).values
            for m in TEACHERS])
    Xmin, Xmax, Xfit = M("min"), M("max"), M("fit_ar1")
    Xsl, Xrs, Xr2 = M("slope"), M("resid_std"), M("r2")
    return {"min": Xmin, "max": Xmax, "fit": Xfit, "slope": Xsl,
            "rstd": Xrs, "r2": Xr2}


def prep_fold(X, tr):
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med)
    mu = Xf[tr].mean(0)
    sd = Xf[tr].std(0) + 1e-8
    return (Xf - mu) / sd, mu, sd


def main():
    t0 = time.time()
    for d in (RES, FIG, LOG):
        d.mkdir(parents=True, exist_ok=True)
    lf = open(LOG / "run_final.log", "w", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} | {msg}"
        print(line, flush=True)
        lf.write(line + "\n")
        lf.flush()

    hm, feat = build_features()
    y = feat["mos"].values
    folds = feat["fold"].values
    n = len(feat)
    log(f"features built: n={n}, folds={pd.Series(folds).value_counts().sort_index().to_dict()}")

    M = feature_matrices(feat)
    Xmin, Xmax, Xfit = M["min"], M["max"], M["fit"]
    Xsl, Xrs, Xr2 = M["slope"], M["rstd"], M["r2"]

    # ---------------- per-teacher horizontal / vertical table ----------------
    log("per-teacher horizontal/vertical comparison...")
    per_rows = []
    for j, m in enumerate(TEACHERS):
        v_whole = Xmax[:, j]
        v_target = Xmin[:, j]
        v_nested = Xfit[:, j]
        mw = metrics(v_whole, y)
        mt = metrics(v_target, y)
        mn = metrics(v_nested, y)
        # paired delta target - whole on common finite pairs
        boot = paired_bootstrap(v_target, v_whole, y, n_boot=2000)
        per_rows.append({
            "teacher": m, "teacher_label": TEACHER_LABEL[m],
            "n_whole": mw["n"], "srcc_whole": mw["srcc"], "plcc_whole": mw["plcc"],
            "krcc_whole": mw["krcc"],
            "n_target": mt["n"], "srcc_target": mt["srcc"], "plcc_target": mt["plcc"],
            "krcc_target": mt["krcc"], "mae_target": mt["mae"],
            "n_nested": mn["n"], "srcc_nested": mn["srcc"], "plcc_nested": mn["plcc"],
            "delta_target_whole": boot["delta_srcc"],
            "delta_ci_low": boot["ci_low"], "delta_ci_high": boot["ci_high"],
        })
    per = pd.DataFrame(per_rows)
    per.to_csv(RES / "teacher_horizontal_vertical.csv", index=False,
               encoding="utf-8-sig")
    log("per-teacher table:\n" + per[["teacher", "srcc_whole", "srcc_target",
                                       "srcc_nested", "delta_target_whole"]].round(3).to_string(index=False))

    # ---------------- model ladder (fixed E3 folds) ----------------
    log("model ladder and OOF predictions...")
    Xspecs = {
        "equal_target": None,
        "oriented_equal_target": None,
        "oriented_equal_whole": None,
        "agree_target": None,
        "isotonic_equal_target": None,
        "ridge_target": np.column_stack([Xmin]),
        "ridge_fit_only": np.column_stack([Xfit]),
        "ridge_target_whole": np.column_stack([Xmin, Xmax]),
        "ridge_target_slope": np.column_stack([Xmin, Xsl]),
        "ridge_target_nested": np.column_stack([Xmin, Xmax, Xsl, Xrs, Xr2]),
        "nstc_full": np.column_stack([Xmin, Xmax, Xsl, Xrs, Xr2]),
    }
    oof = {k: np.full(n, np.nan) for k in Xspecs}
    coefs = {k: [] for k in Xspecs if Xspecs[k] is not None}
    iso_pred_full = np.full(n, np.nan)

    # agreement weights computed from training folds only? Pairwise corr is unsupervised;
    # compute once on all target rows for the unsupervised baseline (no human labels).
    med_min = np.nanmedian(Xmin, axis=0)
    Xmin_f = np.where(np.isfinite(Xmin), Xmin, np.where(np.isfinite(med_min), med_min, 0.0))
    C = np.eye(len(TEACHERS))
    for i in range(len(TEACHERS)):
        for j in range(i + 1, len(TEACHERS)):
            C[i, j] = C[j, i] = spearmanr(Xmin_f[:, i], Xmin_f[:, j]).statistic
    agree = (C.sum(1) - 1) / (len(TEACHERS) - 1)
    w_agree = np.maximum(agree, 0) ** 2
    w_agree = w_agree / w_agree.sum()

    for fold in sorted(np.unique(folds)):
        tr = folds != fold
        te = folds == fold
        Z = {}
        for k, X in [("min", Xmin), ("max", Xmax), ("fit", Xfit),
                     ("slope", Xsl), ("rstd", Xrs), ("r2", Xr2)]:
            Z[k], _, _ = prep_fold(X, tr)

        # unsupervised equal / agreement weighted target consensus
        oof["equal_target"][te] = Z["min"][te].mean(1)
        oof["agree_target"][te] = Z["min"][te] @ w_agree

        # sign-calibrated equal consensus: teacher orientation learned on training folds
        for src, dst in [("min", "oriented_equal_target"),
                         ("max", "oriented_equal_whole")]:
            signs = np.zeros(len(TEACHERS))
            for j in range(len(TEACHERS)):
                v = Z[src][tr, j]
                r = spearmanr(v, y[tr]).statistic
                if np.isfinite(r):
                    signs[j] = 1.0 if r >= 0 else -1.0
            oof[dst][te] = (Z[src][te] * signs).mean(1)

        # isotonic response calibration per teacher fitted on training fold
        iso_mat = np.zeros((n, len(TEACHERS)))
        for j in range(len(TEACHERS)):
            xtr = Xmin[tr, j]
            med = np.nanmedian(xtr)
            med = med if np.isfinite(med) else 0.0
            xtr_f = np.where(np.isfinite(xtr), xtr, med)
            xall_f = np.where(np.isfinite(Xmin[:, j]), Xmin[:, j], med)
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(xtr_f, y[tr])
            iso_mat[:, j] = iso.predict(xall_f)
        oof["isotonic_equal_target"][te] = iso_mat[te].mean(1)

        specs = {
            "ridge_target": Z["min"],
            "ridge_fit_only": Z["fit"],
            "ridge_target_whole": np.column_stack([Z["min"], Z["max"]]),
            "ridge_target_slope": np.column_stack([Z["min"], Z["slope"]]),
            "ridge_target_nested": np.column_stack([Z["min"], Z["max"], Z["slope"], Z["rstd"], Z["r2"]]),
            "nstc_full": np.column_stack([Z["min"], Z["max"], Z["slope"], Z["rstd"], Z["r2"]]),
        }
        for name, X in specs.items():
            mdl = RidgeCV(alphas=ALPHAS)
            mdl.fit(X[tr], y[tr])
            oof[name][te] = mdl.predict(X[te])
            coefs[name].append(np.asarray(mdl.coef_).ravel().copy())

    # ---------------- external / reference predictors ----------------
    ref = {}
    ref["old_raw11"] = hm["raw"].astype(float).values
    ref["old_raw8"] = hm["raw_8"].astype(float).values
    ref["old_pgt11"] = hm["pgt"].astype(float).values
    ref["old_pgt8"] = hm["pgt_8"].astype(float).values
    ref["nima_target"] = Xmin[:, TEACHERS.index("nima")]
    ref["nima_whole"] = Xmax[:, TEACHERS.index("nima")]
    # best single whole-image teacher (by SRCC), computed from per-teacher table
    best_whole_row = per.sort_values("srcc_whole", ascending=False).iloc[0]
    best_whole_teacher = str(best_whole_row["teacher"])
    ref["best_whole_single"] = Xmax[:, TEACHERS.index(best_whole_teacher)]
    # whole-image equal consensus
    Zw = np.column_stack([zscore_vec(Xmax[:, j]) for j in range(len(TEACHERS))])
    ref["whole_consensus"] = np.nanmean(Zw, axis=1)
    # BiCG E6 and zero-shot E2 references
    e6 = pd.read_csv(MOS_DIR / "e6_oof_predictions.csv")[["patch_id", "e6_pred"]]
    ref_df = pd.DataFrame({"patch_id": feat["patch_id"]}).merge(e6, on="patch_id", how="left")
    ref["bicg_e6"] = ref_df["e6_pred"].astype(float).values
    # zero-shot BiCG from E2 seed-averaged predictions (if available)
    e2_path = MOS_DIR / "e2_model_metrics_420.csv"
    # use e1/e2 known value from prior report only if reproducible; fallback skip
    # old label baselines are already in ref

    preds = {}
    for k in ["equal_target", "oriented_equal_target", "oriented_equal_whole",
              "agree_target", "isotonic_equal_target",
              "ridge_target", "ridge_fit_only", "ridge_target_whole",
              "ridge_target_slope", "ridge_target_nested"]:
        preds[k] = oof[k]
    preds["nstc_full"] = oof["nstc_full"]
    preds.update(ref)

    # ---------------- ladder table ----------------
    log("main ladder metrics...")
    ladder_order = [
        ("whole_consensus", "Whole-image teacher consensus (11, fixed polarity)"),
        ("oriented_equal_whole", "Whole-image equal consensus (sign-calibrated)"),
        ("best_whole_single", f"Best whole-image single teacher ({TEACHER_LABEL[best_whole_teacher]})"),
        ("old_raw11", "Raw nested consensus (11)"),
        ("old_raw8", "Raw nested consensus (8)"),
        ("old_pgt11", "PGT (11, in-image area correction)"),
        ("old_pgt8", "PGT (8, in-image area correction)"),
        ("equal_target", "Equal-weight target-box consensus (11, fixed polarity)"),
        ("oriented_equal_target", "Equal-weight target-box consensus (sign-calibrated)"),
        ("agree_target", "Agreement-weighted target consensus (11)"),
        ("isotonic_equal_target", "Isotonic-calibrated equal consensus (5-fold OOF)"),
        ("nima_target", "Best single teacher on target crop (NIMA)"),
        ("ridge_fit_only", "Ridge on nested area-detrended responses (5-fold OOF)"),
        ("ridge_target", "Ridge on target-box readings (5-fold OOF)"),
        ("ridge_target_nested", "Ridge target + all nested features (5-fold OOF)"),
        ("nstc_full", "NSTC: target + nested calibration (5-fold OOF)"),
        ("bicg_e6", "BiCG-Net E6 (PGT8 pre-train + human MOS FT, OOF)"),
    ]
    ladder_rows = []
    for key, label in ladder_order:
        mm = metrics(preds[key], y)
        ladder_rows.append({"key": key, "method": label, **mm})
    ladder = pd.DataFrame(ladder_rows).sort_values("srcc", ascending=False).reset_index(drop=True)
    ladder.to_csv(RES / "main_ladder.csv", index=False, encoding="utf-8-sig")
    log("ladder:\n" + ladder[["method", "n", "srcc", "plcc", "krcc", "mae"]].round(3).to_string(index=False))

    # ---------------- ablation table ----------------
    ablation_order = [
        ("equal_target", "Equal-weight target consensus (fixed polarity)", 0),
        ("oriented_equal_target", "Equal-weight target consensus (sign-calibrated)", 11),
        ("isotonic_equal_target", "Isotonic-calibrated equal target consensus", 11),
        ("ridge_fit_only", "Nested area-detrended responses only", 11),
        ("ridge_target", "Target-box readings only (x_t)", 11),
        ("ridge_target_whole", "+ whole-image readings (x_w)", 22),
        ("ridge_target_slope", "+ area-response slopes (x_s)", 22),
        ("ridge_target_nested", "+ all nested features (x_w,x_s,x_v,x_r2)", 55),
        ("nstc_full", "NSTC full (x_t + all nested features)", 55),
    ]
    abl_rows = []
    for key, label, d in ablation_order:
        mm = metrics(preds[key], y)
        boot = paired_bootstrap(preds[key], preds["ridge_target"], y,
                                n_boot=5000)
        abl_rows.append({"key": key, "method": label, "n_features": d, **mm,
                         "delta_vs_target_ridge": boot["delta_srcc"],
                         "delta_ci_low": boot["ci_low"],
                         "delta_ci_high": boot["ci_high"]})
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(RES / "nstc_ablation.csv", index=False, encoding="utf-8-sig")
    log("ablation:\n" + abl[["method", "srcc", "plcc", "krcc", "mae",
                              "delta_vs_target_ridge"]].round(3).to_string(index=False))

    # ---------------- repeated CV stability ----------------
    log("repeated domain-stratified 5-fold CV...")
    Xsmall = {"ridge_target": np.column_stack([Xmin]),
              "nstc_full": np.column_stack([Xmin, Xmax, Xsl, Xrs, Xr2])}
    rep = {k: [] for k in Xsmall}
    for seed in [20261218, 42, 43, 44, 7]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_s = {k: np.full(n, np.nan) for k in Xsmall}
        for tr, te in skf.split(Xmin, feat["domain"].values):
            for k, X in Xsmall.items():
                Zx, _, _ = prep_fold(X, tr)
                mdl = RidgeCV(alphas=ALPHAS).fit(Zx[tr], y[tr])
                oof_s[k][te] = mdl.predict(Zx[te])
        for k in Xsmall:
            rep[k].append(metrics(oof_s[k], y)["srcc"])
        log(f"  seed {seed}: " + ", ".join(f"{k}={rep[k][-1]:.4f}" for k in Xsmall))
    rep_summary = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)),
                       "values": [float(x) for x in v]} for k, v in rep.items()}
    (RES / "repeated_cv.json").write_text(json.dumps(rep_summary, indent=2),
                                          encoding="utf-8")
    log("repeated CV: " + json.dumps({k: [round(v["mean"], 4), round(v["sd"], 4)]
                                      for k, v in rep_summary.items()}))

    # ---------------- paired bootstrap main comparisons ----------------
    log("paired bootstrap main comparisons...")
    pairs = [
        ("nstc_full", "nima_target"),
        ("nstc_full", "old_pgt8"),
        ("nstc_full", "old_pgt11"),
        ("nstc_full", "old_raw11"),
        ("nstc_full", "equal_target"),
        ("nstc_full", "ridge_target"),
        ("nstc_full", "bicg_e6"),
        ("ridge_target", "nima_target"),
        ("nima_target", "best_whole_single"),
        ("old_pgt8", "old_raw8"),
        ("old_pgt11", "old_raw11"),
        ("nima_target", "equal_target"),
    ]
    boot_rows = []
    for a, b in pairs:
        r = paired_bootstrap(preds[a], preds[b], y, n_boot=10000)
        r.update({"a": a, "b": b})
        boot_rows.append(r)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(RES / "main_paired_bootstrap.csv", index=False, encoding="utf-8-sig")
    log("bootstrap:\n" + boot[["a", "b", "delta_srcc", "ci_low", "ci_high"]].round(3).to_string(index=False))

    # ---------------- calibration and stratified analysis ----------------
    cal = {}
    for key in ["nstc_full", "ridge_target", "nima_target", "old_pgt8"]:
        cal[key] = calibration_stats(preds[key], y)
    (RES / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    log("calibration: " + json.dumps(cal))

    st_rows = []
    for dim, col in [("domain", "domain"), ("level", "level")]:
        for val, idx in pd.DataFrame({"v": feat[col].values}).groupby("v").groups.items():
            idx = np.asarray(list(idx))
            if len(idx) < 10:
                continue
            mm = metrics(preds["nstc_full"][idx], y[idx])
            mn = metrics(preds["nima_target"][idx], y[idx])
            st_rows.append({"dim": dim, "stratum": str(val), "n": len(idx),
                            "nstc_srcc": mm["srcc"], "nstc_plcc": mm["plcc"],
                            "nima_srcc": mn["srcc"]})
    strat = pd.DataFrame(st_rows)
    strat.to_csv(RES / "nstc_stratified.csv", index=False, encoding="utf-8-sig")
    log("stratified domains:\n" + strat[strat["dim"] == "domain"][["stratum", "n", "nstc_srcc", "nima_srcc"]].round(3).to_string(index=False))

    # ---------------- save OOF predictions ----------------
    out = feat[["patch_id", "image_id", "domain", "level", "fold", "mos"]].copy()
    for k, v in preds.items():
        out[k] = v
    out.to_csv(RES / "final_oof_predictions_420.csv", index=False,
               encoding="utf-8-sig")

    # ---------------- summary json ----------------
    summary = {
        "n": int(n),
        "folds": {"n_folds": 5, "per_fold": 84},
        "best_whole_single": {"teacher": best_whole_teacher,
                              "srcc": float(best_whole_row["srcc_whole"])},
        "per_teacher": per.to_dict("records"),
        "ladder": ladder.to_dict("records"),
        "ablation": abl.to_dict("records"),
        "repeated_cv": rep_summary,
        "paired_bootstrap": boot.to_dict("records"),
        "calibration": cal,
        "stratified": strat.to_dict("records"),
        "nstc_teacher_weights_min": {
            m: float(coefs["nstc_full"][0][j]) for j, m in enumerate(TEACHERS)},
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---------------- figures ----------------
    log("drawing figures...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) per-teacher whole vs target dumbbell
    pp = per.sort_values("srcc_target")
    fig, ax = plt.subplots(figsize=(7.4, 5.2), dpi=170)
    yy = np.arange(len(pp))
    ax.hlines(yy, pp["srcc_whole"], pp["srcc_target"], color="#b0bec5", lw=2)
    ax.scatter(pp["srcc_whole"], yy, s=46, color="#8d6e63", label="Whole image ($B_{\\max}$)", zorder=3)
    ax.scatter(pp["srcc_target"], yy, s=46, color="#1565c0", label="Target crop ($B_{\\min}$)", zorder=4)
    ax.axvline(metrics(preds["nstc_full"], y)["srcc"], color="#2e7d32", ls="--", lw=1.5,
               label="NSTC (5-fold OOF)")
    ax.set_yticks(yy)
    ax.set_yticklabels(pp["teacher_label"], fontsize=9)
    ax.set_xlabel("SRCC with human MOS (n=420)")
    ax.set_xlim(-0.02, 0.88)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("Horizontal and vertical teacher comparison")
    fig.tight_layout()
    fig.savefig(FIG / "teacher_whole_vs_target.png", bbox_inches="tight")
    plt.close(fig)

    # 2) ladder
    order = ["whole_consensus", "oriented_equal_whole", "best_whole_single",
             "old_raw11", "old_raw8", "old_pgt11", "old_pgt8", "equal_target",
             "oriented_equal_target", "agree_target", "isotonic_equal_target",
             "nima_target", "ridge_fit_only", "ridge_target",
             "ridge_target_nested", "bicg_e6", "nstc_full"]
    lab = {r["key"]: r["method"] for r in ladder.to_dict("records")}
    vals = [metrics(preds[k], y)["srcc"] for k in order]
    fig, ax = plt.subplots(figsize=(8.2, 6.0), dpi=170)
    colors = ["#2e7d32" if k == "nstc_full" else
              ("#ef6c00" if k == "bicg_e6" else
               ("#1565c0" if k in ("nima_target", "ridge_target", "ridge_target_nested") else "#90a4ae"))
              for k in order]
    bars = ax.barh(order, vals, color=colors)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([lab[k] for k in order], fontsize=8)
    for b_, v in zip(bars, vals):
        ax.text(v + 0.008, b_.get_y() + b_.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=7.5)
    ax.set_xlim(0, max(vals) * 1.16)
    ax.set_xlabel("SRCC with human MOS (n=420)")
    ax.set_title("From whole-image teachers to target-level NSTC")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "nstc_ladder.png", bbox_inches="tight")
    plt.close(fig)

    # 3) ablation
    ab_keys = ["equal_target", "oriented_equal_target", "isotonic_equal_target",
               "ridge_fit_only", "ridge_target", "ridge_target_whole",
               "ridge_target_slope", "ridge_target_nested", "nstc_full"]
    ab_lab = {"equal_target": "Equal target\n(fixed pol.)",
              "oriented_equal_target": "Equal target\n(sign-cal.)",
              "isotonic_equal_target": "Isotonic equal\n(target)",
              "ridge_fit_only": "Ridge\n(nested fit)",
              "ridge_target": "Ridge\n(target only)",
              "ridge_target_whole": "Ridge\n+ whole image",
              "ridge_target_slope": "Ridge\n+ area slope",
              "ridge_target_nested": "Ridge\n+ all nested",
              "nstc_full": "NSTC full\n(target+nested)"}
    av = [metrics(preds[k], y)["srcc"] for k in ab_keys]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=170)
    bars = ax.bar([ab_lab[k] for k in ab_keys], av,
                  color=["#90a4ae", "#90a4ae", "#90a4ae", "#64b5f6", "#64b5f6",
                         "#42a5f5", "#42a5f5", "#1e88e5", "#2e7d32"])
    for b_, v in zip(bars, av):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", fontsize=8)
    ax.set_ylim(0, max(av) * 1.18)
    ax.set_ylabel("SRCC with human MOS (5-fold OOF)")
    ax.set_title("NSTC ablation: target readings and nested-sampling features")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "nstc_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # 4) scatter
    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=170)
    ax.scatter(preds["nstc_full"], y, s=15, alpha=0.55, color="#2e7d32",
               edgecolors="none")
    fit_5p = _logistic_5p
    # plot simple linear trend for visual guide
    b, a = np.polyfit(preds["nstc_full"], y, 1)
    xx = np.linspace(np.nanmin(preds["nstc_full"]), np.nanmax(preds["nstc_full"]), 100)
    ax.plot(xx, a + b * xx, color="#1b5e20", lw=1.5)
    mm = metrics(preds["nstc_full"], y)
    ax.set_xlabel("NSTC score (5-fold OOF)")
    ax.set_ylabel("Human MOS (mos_primary)")
    ax.set_title(f"NSTC vs human MOS: SRCC={mm['srcc']:.3f}, PLCC={mm['plcc']:.3f}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "nstc_scatter.png", bbox_inches="tight")
    plt.close(fig)

    # 5) domain bars
    dom = strat[strat["dim"] == "domain"].sort_values("nstc_srcc")
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=170)
    xx = np.arange(len(dom))
    ax.bar(xx - 0.2, dom["nima_srcc"], width=0.38, color="#90a4ae", label="NIMA target")
    ax.bar(xx + 0.2, dom["nstc_srcc"], width=0.38, color="#2e7d32", label="NSTC")
    ax.set_xticks(xx)
    ax.set_xticklabels([s.replace("_", "\\_") for s in dom["stratum"]], rotation=25,
                       ha="right", fontsize=8)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("SRCC with human MOS")
    ax.set_title("Per-domain SRCC on H420")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "nstc_domain.png", bbox_inches="tight")
    plt.close(fig)

    log(f"done in {time.time() - t0:.1f}s")
    lf.close()


if __name__ == "__main__":
    main()

