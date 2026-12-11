"""
Sensitivity of the seed/sampling gap to the amount of internal randomness of the learner
(six pilot datasets, SHAP, 15 models per condition, 2 master partitions).

  XGBoost      : row subsampling 0.5 / 0.8 / 1.0 (column subsampling kept at 0.8 or 0.5 as listed)
  Random Forest: max_features = sqrt / 0.5 / 1.0 (1.0 = bagging only)
XGBoost with subsample = 1.0 AND colsample = 1.0 is excluded on purpose: the model becomes
deterministic, the seed variance is zero and the comparison loses its meaning.

Usage:  python sensitivity_analysis.py      (needs internet, a few hours)
Output: results/sensitivity_seed_vs_sampling.csv
"""
import os, time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import pilot_experiment as pe

pe.N_RUNS, pe.N_MASTER = 15, 2

CONFIGS = [
    ("XGB", "subsample=0.5, colsample=0.5", dict(subsample=0.5, colsample_bytree=0.5)),
    ("XGB", "subsample=0.8, colsample=0.8 (setting used in the paper)", dict(subsample=0.8, colsample_bytree=0.8)),
    ("XGB", "subsample=1.0, colsample=0.8", dict(subsample=1.0, colsample_bytree=0.8)),
    ("RF", "max_features=sqrt (default)", dict(max_features="sqrt")),
    ("RF", "max_features=0.5", dict(max_features=0.5)),
    ("RF", "max_features=1.0 (bagging only)", dict(max_features=1.0)),
]

CUR = {}


def make(model, seed):                      # replaces pilot_experiment.make
    if model == "XGB":
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                             random_state=seed, n_jobs=-1, verbosity=0, **CUR)
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1, **CUR)


pe.make = make

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    data = pe.load_pilot_data()
    srows = []
    t0 = time.time()
    for model, label, params in CONFIGS:
        CUR.clear()
        CUR.update(params)
        for name, (X, y) in data.items():
            res = np.array([np.concatenate(pe.run(X, y, model, m)) for m in range(pe.N_MASTER)]).mean(0)
            js, ss, jp, sp = res
            srows.append(dict(model=model, config=label, dataset=name,
                              J_seed=js, J_samp=jp, S_seed=ss, S_samp=sp, dJ=js - jp, dS=ss - sp))
        print(f"[{(time.time()-t0)/60:.1f} min] {model} | {label} done")

    S = pd.DataFrame(srows)
    out = []
    for (model, label), g in S.groupby(["model", "config"], sort=False):
        row = dict(model=model, config=label)
        for metric in ["dJ", "dS"]:
            d = g[metric].values
            row[f"{metric}_mean"] = d.mean()
            row[f"{metric}_positive"] = f"{(d>0).sum()}/{len(d)}"
            row[f"{metric}_p"] = wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) else np.nan
        row["J_seed_mean"] = g.J_seed.mean()
        row["J_samp_mean"] = g.J_samp.mean()
        out.append(row)
    T = pd.DataFrame(out)
    print("\n=========== SENSITIVITY (mean over the six pilot datasets; p = one-sided Wilcoxon) ===========")
    print(T.round(3).to_string(index=False))
    print("\nPer dataset (dS = Spearman seed minus sampling):")
    print(S.pivot_table(index=["model", "config"], columns="dataset", values="dS", sort=False).round(3).to_string())
    S.to_csv(os.path.join("results", "sensitivity_seed_vs_sampling.csv"), index=False)
