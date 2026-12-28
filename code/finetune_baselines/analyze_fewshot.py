# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

BASE = Path(r"D:\2026_04_13_output_iqa\2026-12-22_IQA_FT_Baselines")
RES = BASE / "results" / "fewshot"
sys.path.insert(0, str(BASE / "code"))
import run_finetune_baselines as rfb

full_metrics = pd.read_csv(BASE / "results" / "finetune_metrics.csv").set_index("model")
full_srcc = {"nstc": float(full_metrics.loc["nstc_full", "srcc"]),
             "ridge_target": float(full_metrics.loc["ridge_target", "srcc"]),
             "topiq_nr": float(full_metrics.loc["topiq_nr", "srcc"]),
             "musiq": float(full_metrics.loc["musiq", "srcc"])}

def load_frac(frac):
    pct = int(round(frac * 100))
    nstc = pd.read_csv(RES / f"fewshot_nstc_ridge_frac{pct}_sub20261222.csv")
    m = nstc[["patch_id", "fold", "y_true", "nstc", "ridge_target"]].copy()
    for model in ["topiq_nr", "musiq"]:
        d = pd.read_csv(RES / f"fewshot_{model}_frac{pct}_sub20261222.csv")
        d = d.rename(columns={"pred": model, "mos_primary": "y_true"})
        m = m.merge(d[["patch_id", model]], on="patch_id", how="inner")
    return m

# retention table
rows = []
for frac in [0.10, 0.25]:
    m = load_frac(frac)
    for col in ["nstc", "ridge_target", "topiq_nr", "musiq"]:
        mm = rfb.metrics(m[col].values, m["y_true"].values)
        rows.append({"fraction": frac, "model": col, "srcc": mm["srcc"], "plcc": mm["plcc"],
                     "krcc": mm["krcc"], "mae": mm["mae"], "full_srcc": full_srcc[col],
                     "retention": mm["srcc"] / full_srcc[col],
                     "drop": full_srcc[col] - mm["srcc"]})
pd.DataFrame(rows).to_csv(RES / "fewshot_retention.csv", index=False, encoding="utf-8-sig")

# paired bootstrap at each fraction
all_boot = []
for frac in [0.10, 0.25]:
    m = load_frac(frac)
    comps = [("musiq", "nstc"), ("topiq_nr", "nstc"), ("nstc", "ridge_target"),
             ("musiq", "topiq_nr")]
    b = rfb.paired_bootstrap(m, comps, n_boot=5000, seed=20261222)
    b["fraction"] = frac
    all_boot.append(b)
pd.concat(all_boot, ignore_index=True).to_csv(RES / "fewshot_paired_bootstrap.csv", index=False,
                                              encoding="utf-8-sig")
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(pd.concat(all_boot, ignore_index=True).round(4).to_string(index=False))
