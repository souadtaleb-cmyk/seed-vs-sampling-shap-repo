"""
Pilot experiment (six datasets, XGBoost and Random Forest, SHAP only).

This is the first version of the controlled comparison. It was used to formulate the
hypothesis that was then tested on new datasets (see confirmatory_experiment.py).
Protocol, same as in the confirmatory run:
  * stratified 20% reference set, never used for training, SHAP computed on it for all models;
  * seed condition: one fixed training set, 30 seeds; sampling condition: 30 training sets of the
    same size from repeated stratified 5-fold CV, seed fixed at 0;
  * Spearman and Jaccard@5 between the mean |SHAP| vectors of all model pairs.

Usage:  python pilot_experiment.py            (needs internet, about one hour)
        python pilot_experiment.py --quick    (10 models per condition)
Output: results/pilot_seed_vs_sampling.csv
"""
import argparse, io, itertools, os, urllib.request, warnings, zipfile

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

N_RUNS = 30            # models per condition
TOPK = 5
REF_FRAC = 0.20        # reference set, never used for training
N_MASTER = 3           # number of master partitions that are averaged


def _clean(X, y):
    X = pd.get_dummies(pd.DataFrame(X), drop_first=True).apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X = X.fillna(X.median())
    X = X.loc[:, X.nunique() > 1]
    y = pd.Series(np.asarray(y).ravel())
    y = (y != y.value_counts().idxmax()).astype(int)   # less frequent class = positive
    return X.values.astype(float), y.values


def _uci_zip(id_, slug, pick):
    url = f"https://archive.ics.uci.edu/static/public/{id_}/{slug}.zip"
    zf = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    return zf.open([n for n in zf.namelist() if pick(n)][0])


def load_pilot_data():
    from sklearn.datasets import fetch_openml, load_breast_cancer
    from ucimlrepo import fetch_ucirepo
    D = {}

    def uci(name, id_):
        try:
            d = fetch_ucirepo(id=id_)
            X, y = d.data.features, d.data.targets.iloc[:, 0]
            if name == "Heart":
                y = (pd.to_numeric(y) > 0).astype(int)
            D[name] = _clean(X, y)
        except Exception as e:
            print(f"[!] {name} could not be loaded: {e}")

    try:
        a = fetch_openml("diabetes", version=1, as_frame=True)
        X = a.data.copy()
        for c in ["plas", "pres", "skin", "insu", "mass"]:    # Pima: zeros are missing values
            if c in X:
                X[c] = X[c].replace(0, np.nan)
        D["Pima"] = _clean(X, a.target)
    except Exception as e:
        print("[!] Pima could not be loaded:", e)
    uci("Heart", 45)
    b = load_breast_cancer(as_frame=True)
    D["BreastCancer"] = _clean(b.data, b.target)
    uci("Hepatitis", 46)
    try:   # Cervical: target = Biopsy, the three other screening tests are removed (leakage)
        cer = pd.read_csv(_uci_zip(383, "cervical+cancer+risk+factors", lambda n: n.endswith(".csv")), na_values="?")
        D["Cervical"] = _clean(cer.drop(columns=["Hinselmann", "Schiller", "Citology", "Biopsy"]), cer["Biopsy"])
    except Exception as e:
        print("[!] Cervical could not be loaded:", e)
    try:   # Arrhythmia: class 1 = normal, the rest = arrhythmia
        arr = pd.read_csv(_uci_zip(5, "arrhythmia", lambda n: n.endswith(".data")), header=None, na_values="?")
        D["Arrhythmia"] = _clean(arr.iloc[:, :-1], arr.iloc[:, -1])
    except Exception as e:
        print("[!] Arrhythmia could not be loaded:", e)
    return D


def make(model, seed):
    # subsample/colsample < 1: without them XGBoost is deterministic and the seed variance would be zero
    if model == "XGB":
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbosity=0)
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)


def shap_importance(m, Xref):
    sv = shap.TreeExplainer(m).shap_values(Xref)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return np.abs(sv).mean(0)


def stability(imps):
    imps = np.array(imps)
    J, S = [], []
    tops = [set(np.argsort(-v)[:TOPK]) for v in imps]
    for i, j in itertools.combinations(range(len(imps)), 2):
        J.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
        S.append(spearmanr(imps[i], imps[j])[0])
    return np.nanmean(J), np.nanmean(S)


def run(X, y, model, master=0):
    """Returns ((Jaccard, Spearman) seed condition, (Jaccard, Spearman) sampling condition)."""
    Xp, Xr, yp, yr = train_test_split(X, y, test_size=REF_FRAC, stratify=y, random_state=master)   # a) common reference set
    Xt, _, yt, _ = train_test_split(Xp, yp, test_size=0.2, stratify=yp, random_state=master)       # b) fixed training set
    seed_imps = [shap_importance(make(model, s).fit(Xt, yt), Xr) for s in range(N_RUNS)]
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=int(np.ceil(N_RUNS / 5)), random_state=master)
    samp_imps = []                                                                                  # c) different training sets
    for k, (tr, _) in enumerate(rskf.split(Xp, yp)):
        if k >= N_RUNS:
            break
        samp_imps.append(shap_importance(make(model, 0).fit(Xp[tr], yp[tr]), Xr))
    return stability(seed_imps), stability(samp_imps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        N_RUNS = 10
    os.makedirs("results", exist_ok=True)
    data = load_pilot_data()
    rows = []
    for name, (X, y) in data.items():
        print(f"{name}: n={len(y)}, p={X.shape[1]}, prevalence={y.mean():.2f}")
        for model in ["XGB", "RF"]:
            res = np.array([np.concatenate(run(X, y, model, m)) for m in range(N_MASTER)]).mean(0)
            js, ss, jp, sp = res
            rows.append(dict(dataset=name, model=model, J_seed=js, J_samp=jp, S_seed=ss, S_samp=sp, dJ=js - jp, dS=ss - sp))
            print(f"   {model}: Jaccard seed={js:.3f} samp={jp:.3f} | Spearman seed={ss:.3f} samp={sp:.3f}")
    R = pd.DataFrame(rows)
    print("\n", R.round(3).to_string(index=False))
    print("\nPaired one-sided Wilcoxon test (seed > sampling) across the datasets:")
    for model in ["XGB", "RF"]:
        r = R[R.model == model]
        for metric in ["dJ", "dS"]:
            d = r[metric].values
            p = wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) and len(d) >= 5 else np.nan
            print(f"{model} {metric}: mean gap={d.mean():+.3f}, positive {(d>0).sum()}/{len(d)}, p={p:.3f}")
    R.to_csv(os.path.join("results", "pilot_seed_vs_sampling.csv"), index=False)
