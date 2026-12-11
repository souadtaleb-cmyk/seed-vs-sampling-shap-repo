"""Variance decomposition of SHAP feature importance: training sample versus random seed.

Crossed design: K training samples x S seeds = K*S models per (dataset, learner).
For every feature a two-way random-effects ANOVA (one observation per cell) gives the
variance due to the sample, to the seed and to the interaction/residual; they are summed
over features. R = (V_sample + V_resid) / (V_seed + V_resid).

Usage
    python vc_decomposition.py                 # full run (internet, several hours); resumes from results/vc_results.csv
    python vc_decomposition.py --synthetic     # offline smoke test on synthetic data
    python vc_decomposition.py --quick         # K = S = 3 on the real data
    python vc_decomposition.py --analyse-only  # summary statistics from results/vc_results.csv
"""
import argparse, itertools, io, os, time, urllib.request, warnings, zipfile
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

K, S = 10, 10
MODELS = ["XGB", "LGBM", "RF", "ET"]
REF_FRAC, MIN_N, MIN_MINORITY, MIN_P, MAX_N = 0.20, 150, 25, 8, 3000
SYNTH = False
OUT = os.path.join("results", "vc_results.csv")

# ---------- data (same cleaning as the confirmatory experiment) ----------
def _clean(X, y):
    X = pd.DataFrame(X).copy()
    for c in list(X.columns):                      # identifiers / free text: dropped
        if X[c].dtype == object and X[c].nunique() > 20: X = X.drop(columns=c)
        elif X[c].nunique() >= len(X) and X[c].dtype != float: X = X.drop(columns=c)
    X = pd.get_dummies(X, drop_first=True).apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X = X.fillna(X.median())
    X = X.loc[:, X.nunique() > 1]
    y = pd.Series(np.asarray(y).ravel())
    ok = y.notna().values
    X, y = X.loc[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
    if y.nunique() > 20 or (pd.api.types.is_float_dtype(y) and (y.dropna() % 1 != 0).any()): raise ValueError("continuous target")
    y = (y != y.value_counts().idxmax()).astype(int)      # less frequent class = 1
    return X.values.astype(float), y.values

def add(D, name, X, y, explor=False):
    try:
        X, y = _clean(X, y)
        n, p, m = len(y), X.shape[1], int(min(y.sum(), (1 - y).sum()))
        if n < MIN_N or m < MIN_MINORITY or p < MIN_P:
            print(f"[skip] {name}: n={n}, p={p}, minority={m} (below the inclusion thresholds)"); return
        if n > MAX_N:
            idx, _ = train_test_split(np.arange(n), train_size=MAX_N, stratify=y, random_state=0)
            X, y = X[idx], y[idx]
        D[name] = (X, y, explor)
    except Exception as e:
        print(f"[!] {name} not loaded: {e}")

def uci(D, name, id_, tcol=None, explor=False):
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=id_)
        y = d.data.targets
        y = y[tcol] if tcol else y.iloc[:, 0]
        add(D, name, d.data.features, y, explor)
    except Exception as e:
        print(f"[!] {name} not loaded: {e}")

def uci_zip(D, name, id_, slug, explor=False):
    try:
        raw = urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{id_}/{slug}.zip", timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        f = [n for n in z.namelist() if n.endswith((".csv", ".data"))][0]
        if name == "Cervical":
            df = pd.read_csv(z.open(f), na_values="?")
            y = df["Biopsy"]
            X = df.drop(columns=["Biopsy", "Hinselmann", "Schiller", "Citology"], errors="ignore")  # the other screening tests are leakage
        else:
            df = pd.read_csv(z.open(f), header=None, na_values="?")
            y, X = df.iloc[:, -1], df.iloc[:, :-1]
        add(D, name, X, y, explor)
    except Exception as e:
        print(f"[!] {name} not loaded: {e}")


def load_subset():
    from sklearn.datasets import fetch_openml, load_breast_cancer
    D = {}
    if SYNTH:
        from sklearn.datasets import make_classification
        for nm, n, p, sep in [("synA", 300, 12, 0.6), ("synB", 800, 15, 1.0)]:
            X, y = make_classification(n_samples=n, n_features=p, n_informative=6, class_sep=sep, weights=[0.7], random_state=1)
            add(D, nm, X, y)
        return D
    try:
        a = fetch_openml("diabetes", version=1, as_frame=True); X = a.data.copy()
        for c in ["plas", "pres", "skin", "insu", "mass"]:
            if c in X: X[c] = X[c].replace(0, np.nan)
        add(D, "Pima", X, a.target)
    except Exception as e: print("[!] Pima :", e)
    uci(D, "Heart", 45); uci(D, "Hepatitis", 46)
    for name, id_ in [("ILPD", 225), ("HeartFailure", 519), ("BreastCancerOrig", 15), ("SPECT", 95)]: uci(D, name, id_)
    uci(D, "Cardiotocography", 193, "NSP")
    try:
        a = fetch_openml("sick", version=1, as_frame=True); add(D, "sick", a.data, a.target)
    except Exception as e: print("[!] sick :", e)
    return D

def load_full():
    from sklearn.datasets import fetch_openml, load_breast_cancer
    D = {}
    # --- the six pilot datasets (used to formulate the hypothesis) ---
    try:
        a = fetch_openml("diabetes", version=1, as_frame=True)
        X = a.data.copy()
        for c in ["plas", "pres", "skin", "insu", "mass"]:
            if c in X: X[c] = X[c].replace(0, np.nan)
        add(D, "Pima", X, a.target, True)
    except Exception as e: print("[!] Pima :", e)
    uci(D, "Heart", 45, explor=True)
    b = load_breast_cancer(as_frame=True); add(D, "BreastCancer", b.data, b.target, True)
    uci(D, "Hepatitis", 46, explor=True)
    uci_zip(D, "Cervical", 383, "cervical+cancer+risk+factors", True)
    uci_zip(D, "Arrhythmia", 5, "arrhythmia", True)
    # --- confirmatory datasets ---
    for name, id_, tcol in [("ILPD", 225, None), ("CKD", 336, None), ("HeartFailure", 519, None),
                            ("EarlyDiabetes", 529, None), ("MammoMass", 161, None), ("Parkinsons", 174, None),
                            ("Vertebral", 212, None), ("DR_Debrecen", 329, None), ("ThoracicSurgery", 277, None),
                            ("BreastCancerOrig", 15, None), ("BreastCancerLjubljana", 14, None),
                            ("Cardiotocography", 193, "NSP"), ("SPECT", 95, None), ("SPECTF", 96, None)]:
        uci(D, name, id_, tcol)
    for name in ["sick", "hypothyroid", "mammography"]:
        try:
            a = fetch_openml(name, version=1, as_frame=True)
            add(D, name, a.data, a.target)
        except Exception as e: print(f"[!] {name} not loaded: {e}")
    return D


# ---------- models ----------
def make(model, seed):
    if model == "XGB":
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbosity=0)
    if model == "LGBM":
        return LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.1, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=seed, n_jobs=-1, verbose=-1)
    if model == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    return ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=-1)

def shap_importance(m, Xr):
    sv = shap.TreeExplainer(m).shap_values(Xr)
    if isinstance(sv, list): sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3: sv = sv[:, :, 1]
    return np.abs(sv).mean(0)


def rel_imp(m, Xr):
    v = shap_importance(m, Xr); return v / v.sum()          # relative importance (sums to 1)

def mean_pair_spearman(M):                                  # M: (n_models, p)
    return np.nanmean([spearmanr(M[i], M[j])[0] for i, j in itertools.combinations(range(len(M)), 2)])

# ---------- crossed design + variance components ----------
def crossed(X, y, model, master=0):
    Xp, Xr, yp, yr = train_test_split(X, y, test_size=REF_FRAC, stratify=y, random_state=master)
    # K training samples: 80% of the pool, from repeated stratified 5-fold splits
    samples = []
    r = 0
    while len(samples) < K:
        for tr, _ in StratifiedKFold(n_splits=5, shuffle=True, random_state=master * 100 + r).split(Xp, yp):
            samples.append(tr)
            if len(samples) == K: break
        r += 1
    I = np.zeros((K, S, X.shape[1]))
    for k, tr in enumerate(samples):
        for s in range(S):
            I[k, s] = rel_imp(make(model, s).fit(Xp[tr], yp[tr]), Xr)
    # two-way random-effects ANOVA, one observation per cell, for each feature j
    gm = I.mean((0, 1)); rm = I.mean(1); cm = I.mean(0)             # rm: (K,p) means per sample; cm: (S,p) means per seed
    SSA = S * ((rm - gm) ** 2).sum(0); SSB = K * ((cm - gm) ** 2).sum(0)
    SSE = ((I - rm[:, None, :] - cm[None, :, :] + gm) ** 2).sum((0, 1))
    MSA, MSB, MSE = SSA / (K - 1), SSB / (S - 1), SSE / ((K - 1) * (S - 1))
    v_samp = np.maximum((MSA - MSE) / S, 0); v_seed = np.maximum((MSB - MSE) / K, 0); v_int = MSE
    vs, vd, vi = v_samp.sum(), v_seed.sum(), v_int.sum()           # summed over features
    tot = vs + vd + vi
    # observed stability in the same grid: seeds vary at a fixed sample, and the reverse
    S_seed = np.mean([mean_pair_spearman(I[k]) for k in range(K)])
    S_samp = np.mean([mean_pair_spearman(I[:, s]) for s in range(S)])
    R = (vs + vi) / (vd + vi)                                      # (sample + residual variance) / (seed + residual variance)
    return dict(var_sample=vs / tot, var_seed=vd / tot, var_resid=vi / tot, ratio=R, S_seed=S_seed, S_samp=S_samp, gap=S_seed - S_samp)


def analyse(out=None):
    R = pd.read_csv(out or OUT)
    by = R.groupby("dataset")[["ratio", "gap"]].mean()
    print(f"{len(R)} (dataset, learner) cells, {R.dataset.nunique()} datasets")
    print(f"Cells with R > 1: {(R.ratio > 1).sum()}/{len(R)} ({(R.ratio > 1).mean():.0%})   (go/no-go threshold: 75%)")
    if len(by) >= 4:
        print(f"Spearman rho(log R, gap) over {len(by)} datasets: {spearmanr(np.log(by.ratio), by.gap)[0]:.2f}   (threshold: 0.60)")
    print("\nMean shares, ratio and gap by learner:")
    print(R.groupby("model")[["var_sample", "var_seed", "var_resid", "ratio", "gap"]].mean().round(3).to_string())
    for mod, g in R.groupby("model"):
        print(f"  {mod:5s}: R > 1 in {(g.ratio > 1).sum()}/{len(g)} datasets; rho(log R, gap) = {spearmanr(np.log(g.ratio), g.gap)[0]:.2f}")
    print(f"\nOverall mean shares: sample {R.var_sample.mean():.3f}, seed {R.var_seed.mean():.3f}, residual {R.var_resid.mean():.3f}")
    n = R.groupby("dataset").n.first()
    print(f"rho(log R, log n) over datasets: {spearmanr(np.log(by.ratio), np.log(n.loc[by.index]))[0]:.2f}")


def run():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT); done = set(zip(old.dataset, old.model))
    data = load_subset() if SYNTH else load_full()
    print(f"\n{len(data)} datasets: {list(data)}\n")
    for name, (X, y, _) in data.items():
        for model in MODELS:
            if (name, model) in done: continue
            t0 = time.time()
            res = crossed(X, y, model)
            row = dict(dataset=name, model=model, n=len(y), p=X.shape[1], **res)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"{name:18s} {model:5s} n={len(y):5d} p={X.shape[1]:3d} | sample={res['var_sample']:.2f} seed={res['var_seed']:.2f} "
                  f"resid={res['var_resid']:.2f} | R={res['ratio']:.2f} | gap={res['gap']:+.3f} | {time.time()-t0:.0f}s")
    analyse()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    if a.quick: K, S = 3, 3
    if a.synthetic:
        SYNTH = True; K, S = 4, 4; OUT = os.path.join("results", "vc_results_synthetic.csv")
    if a.analyse_only: analyse()
    else: run()
