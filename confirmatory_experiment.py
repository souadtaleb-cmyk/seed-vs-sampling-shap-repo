"""
Confirmatory experiment: SHAP / permutation-importance stability across random seeds
versus across training samples, on public clinical tabular datasets.

For every dataset and learner:
  * a stratified 20% reference set is held out and never used for training;
    explanations of ALL models are computed on it;
  * seed condition    : one fixed training set (80% of the pool), seeds 0..29;
  * sampling condition: 30 training sets of the same size from repeated stratified
                        5-fold CV (6 repeats) of the pool, seed fixed at 0;
  * stability = mean Spearman correlation of importance vectors and mean Jaccard index
    of the top-5 features over all 435 model pairs; the gap is seed minus sampling;
  * everything is repeated for two master partitions (random_state 0 and 1) and averaged.

Usage:
  python confirmatory_experiment.py              # full run (several hours, needs internet)
  python confirmatory_experiment.py --quick      # 8 models per condition, 1 partition
  python confirmatory_experiment.py --synthetic  # tiny offline check on synthetic data
  python confirmatory_experiment.py --analyse-only   # only re-run the statistics on results/ext_results.csv

The run resumes automatically: finished (dataset, learner) pairs found in the output
CSV are skipped, so the script can simply be started again after an interruption.
"""
import argparse, io, itertools, os, time, urllib.request, warnings, zipfile

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

N_RUNS, N_MASTER, TOPK, REF_FRAC = 30, 2, 5, 0.20
MIN_N, MIN_MINORITY, MIN_P, MAX_N = 150, 25, 8, 3000   # inclusion rules, fixed before the confirmatory run
PERM_MAXP = 60            # permutation importance only if the number of features is <= 60 (speed)
OUT = os.path.join("results", "ext_results.csv")
MODELS = ["XGB", "LGBM", "RF", "ET"]


# ---------------------------------------------------------------- 1) data
def _clean(X, y):
    """Common preprocessing. Minority class is coded 1."""
    X = pd.DataFrame(X).copy()
    for c in list(X.columns):                      # drop identifiers and free text
        if X[c].dtype == object and X[c].nunique() > 20:
            X = X.drop(columns=c)
        elif X[c].nunique() >= len(X) and X[c].dtype != float:
            X = X.drop(columns=c)
    X = pd.get_dummies(X, drop_first=True).apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X = X.fillna(X.median())                       # median imputation (done before splitting, same in both conditions)
    X = X.loc[:, X.nunique() > 1]                  # constant columns removed
    y = pd.Series(np.asarray(y).ravel())
    ok = y.notna().values
    X, y = X.loc[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
    if y.nunique() > 20 or (pd.api.types.is_float_dtype(y) and (y.dropna() % 1 != 0).any()):
        raise ValueError("continuous target")
    y = (y != y.value_counts().idxmax()).astype(int)      # less frequent class = positive
    return X.values.astype(float), y.values


def add(D, name, X, y, pilot=False):
    """Apply the inclusion rules, subsample large datasets, register the dataset."""
    try:
        X, y = _clean(X, y)
        n, p, m = len(y), X.shape[1], int(min(y.sum(), (1 - y).sum()))
        if n < MIN_N or m < MIN_MINORITY or p < MIN_P:
            print(f"[skip] {name}: n={n}, p={p}, minority={m} (below inclusion thresholds)")
            return
        if n > MAX_N:                                # stratified subsample to 3000 rows
            idx, _ = train_test_split(np.arange(n), train_size=MAX_N, stratify=y, random_state=0)
            X, y = X[idx], y[idx]
        D[name] = (X, y, pilot)
    except Exception as e:
        print(f"[!] {name} could not be loaded: {e}")


def uci(D, name, id_, tcol=None, pilot=False):
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=id_)
        y = d.data.targets
        y = y[tcol] if tcol else y.iloc[:, 0]
        add(D, name, d.data.features, y, pilot)
    except Exception as e:
        print(f"[!] {name} could not be loaded: {e}")


def uci_zip(D, name, id_, slug, pilot=False):
    """Datasets read directly from the UCI zip file (Cervical, Arrhythmia)."""
    try:
        raw = urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{id_}/{slug}.zip", timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        f = [n for n in z.namelist() if n.endswith((".csv", ".data"))][0]
        if name == "Cervical":
            df = pd.read_csv(z.open(f), na_values="?")
            y = df["Biopsy"]                         # target = biopsy result
            X = df.drop(columns=["Biopsy", "Hinselmann", "Schiller", "Citology"], errors="ignore")  # other screening tests = leakage
        else:
            df = pd.read_csv(z.open(f), header=None, na_values="?")
            y, X = df.iloc[:, -1], df.iloc[:, :-1]
        add(D, name, X, y, pilot)
    except Exception as e:
        print(f"[!] {name} could not be loaded: {e}")


def load_all():
    from sklearn.datasets import fetch_openml, load_breast_cancer
    D = {}
    # --- the six pilot datasets (they were used to formulate the hypothesis, not for the primary test) ---
    try:
        a = fetch_openml("diabetes", version=1, as_frame=True)
        X = a.data.copy()
        for c in ["plas", "pres", "skin", "insu", "mass"]:     # Pima: zeros are missing values
            if c in X:
                X[c] = X[c].replace(0, np.nan)
        add(D, "Pima", X, a.target, True)
    except Exception as e:
        print("[!] Pima:", e)
    uci(D, "Heart", 45, pilot=True)
    b = load_breast_cancer(as_frame=True)
    add(D, "BreastCancer", b.data, b.target, True)
    uci(D, "Hepatitis", 46, pilot=True)
    uci_zip(D, "Cervical", 383, "cervical+cancer+risk+factors", True)
    uci_zip(D, "Arrhythmia", 5, "arrhythmia", True)
    # --- candidate confirmatory datasets ---
    # MammoMass, Vertebral and mammography fail the inclusion rule (fewer than 8 features) and are skipped.
    # Parkinsons and DR_Debrecen were planned but did not load in the original run (duplicate column
    # names in the downloaded table break _clean); they were not added afterwards, see the paper.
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
        except Exception as e:
            print(f"[!] {name} could not be loaded: {e}")
    return D


def load_synthetic():
    """Offline smoke test only; not used for any result in the paper."""
    from sklearn.datasets import make_classification
    D = {}
    for i, (n, p) in enumerate([(300, 10), (400, 70), (250, 12), (500, 9), (300, 15), (350, 11), (280, 10), (320, 12)]):
        X, y = make_classification(n, p, n_informative=4, weights=[.7], random_state=i)
        D[f"syn{i}"] = (X, y, i < 2)
    return D


# ---------------------------------------------------------------- 2) learners and explanations
def make(model, seed):
    # Subsampling < 1 is switched on for the boosting models: without it the seed has no effect.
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
    """Mean absolute TreeSHAP value of each feature over the reference rows."""
    sv = shap.TreeExplainer(m).shap_values(Xr)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return np.abs(sv).mean(0)


def perm_importance(m, Xr, yr):
    """Drop in ROC AUC after permuting a feature (5 repeats, fixed permutation seed)."""
    try:
        m.set_params(n_jobs=1)               # many short calls: multithreading only slows them down
    except Exception:
        pass
    return permutation_importance(m, Xr, yr, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=1).importances_mean


def explain(m, Xr, yr):
    d = {"shap": shap_importance(m, Xr)}
    d["perm"] = perm_importance(m, Xr, yr) if Xr.shape[1] <= PERM_MAXP else None
    return d


def stability(imps):
    """Mean Jaccard@TOPK and mean Spearman over all pairs of importance vectors."""
    imps = np.array(imps)
    J, S = [], []
    tops = [set(np.argsort(-v, kind="stable")[:TOPK]) for v in imps]
    for i, j in itertools.combinations(range(len(imps)), 2):
        J.append(len(tops[i] & tops[j]) / len(tops[i] | tops[j]))
        S.append(spearmanr(imps[i], imps[j])[0])
    return np.nanmean(J), np.nanmean(S)


# ---------------------------------------------------------------- 3) controlled protocol
def run(X, y, model, master):
    # a) common reference set: explanations of ALL models of both conditions are computed here
    Xp, Xr, yp, yr = train_test_split(X, y, test_size=REF_FRAC, stratify=y, random_state=master)
    # b) seed condition: the SAME training set (80% of the pool), only the model seed changes
    Xt, _, yt, _ = train_test_split(Xp, yp, test_size=0.2, stratify=yp, random_state=master)
    seed_i = [explain(make(model, s).fit(Xt, yt), Xr, yr) for s in range(N_RUNS)]
    # c) sampling condition: a different training set at each run (same size), seed fixed at 0
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=int(np.ceil(N_RUNS / 5)), random_state=master)
    samp_i = []
    for k, (tr, _) in enumerate(rskf.split(Xp, yp)):
        if k >= N_RUNS:
            break
        samp_i.append(explain(make(model, 0).fit(Xp[tr], yp[tr]), Xr, yr))
    out = {}
    for e in ["shap", "perm"]:
        if seed_i[0][e] is None:
            continue
        out[e] = np.array(stability([d[e] for d in seed_i]) + stability([d[e] for d in samp_i]))
    return out


def main(data):
    print(f"\n{len(data)} datasets loaded, {sum(not v[2] for v in data.values())} confirmatory: {list(data)}\n")
    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.dataset, old.model))
    for name, (X, y, pilot) in data.items():
        for model in MODELS:
            if (name, model) in done:
                continue
            t0 = time.time()
            per = [run(X, y, model, m) for m in range(N_MASTER)]
            rows = []
            for e in per[0]:
                js, ss, jp, sp = np.mean([p[e] for p in per], axis=0)
                rows.append(dict(dataset=name, model=model, explainer=e, explor=pilot, n=len(y), p=X.shape[1],
                                 prev=round(y.mean(), 3), J_seed=js, J_samp=jp, S_seed=ss, S_samp=sp,
                                 dJ=js - jp, dS=ss - sp))
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            r = rows[0]
            print(f"{name:22s} {model:5s} n={len(y):5d} p={X.shape[1]:3d} | SHAP Spearman seed={r['S_seed']:.3f} "
                  f"samp={r['S_samp']:.3f} gap={r['dS']:+.3f} | {time.time()-t0:.0f}s")


# ---------------------------------------------------------------- 4) analysis (primary hypothesis fixed before the run)
def holm(ps):
    ps = np.array(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run_max = 0
    for rank, i in enumerate(o):
        run_max = max(run_max, (m - rank) * ps[i])
        adj[i] = min(1, run_max)
    return adj


def wil(d):
    d = np.asarray(d, float)
    return wilcoxon(d, alternative="greater").pvalue if len(d) >= 6 and np.any(d != 0) else np.nan


def boot_ci(d, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = rng.choice(d, (B, len(d))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def analyse():
    R = pd.read_csv(OUT)
    C = R[~R.explor]
    print("\n" + "=" * 90)
    print("PRIMARY HYPOTHESIS (fixed before the confirmatory run): on the confirmatory datasets, SHAP (TreeExplainer),")
    print("Spearman, mean of the 4 learners per dataset: stability across seeds is greater than across training samples.")
    print("Test: one-sided exact Wilcoxon signed-rank test across datasets (single primary test, no correction).")
    P = C[C.explainer == "shap"].groupby("dataset")[["dS", "dJ"]].mean()
    d = P.dS.values
    lo, hi = boot_ci(d)
    p1 = wil(d)
    print(f"  datasets = {len(d)} | mean Spearman gap = {d.mean():+.3f} [95% bootstrap CI {lo:+.3f}, {hi:+.3f}] | "
          f"gap>0 in {(d>0).sum()}/{len(d)} datasets | p = {p1:.4f}")
    print("=> PRIMARY:", "CONFIRMED" if (p1 < 0.05 and d.mean() > 0) else "NOT confirmed")

    print("\nSECONDARY (SHAP, confirmatory datasets), Holm correction over 8 tests (4 learners x 2 metrics):")
    rows = []
    for mod in MODELS:
        for met in ["dS", "dJ"]:
            v = C[(C.explainer == "shap") & (C.model == mod)][met].values
            rows.append((mod, met, v.mean(), int((v > 0).sum()), len(v), wil(v)))
    adj = holm([r[5] for r in rows])
    for r, a in zip(rows, adj):
        print(f"  {r[0]:5s} {r[1]}: mean {r[2]:+.3f}, positive {r[3]}/{r[4]}, raw p={r[5]:.4f}, Holm p={a:.4f}")

    print("\nOTHER EXPLANATION (permutation importance, confirmatory datasets with p<=60), Spearman, mean over learners:")
    Q = C[C.explainer == "perm"].groupby("dataset")["dS"].mean().values
    if len(Q) >= 6:
        lo, hi = boot_ci(Q)
        print(f"  datasets = {len(Q)} | mean gap = {Q.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | positive {(Q>0).sum()}/{len(Q)} | p = {wil(Q):.4f}")
    else:
        print("  not enough datasets.")

    print("\nALL DATASETS (pilot included), SHAP, Spearman, mean over learners (descriptive):")
    A = R[R.explainer == "shap"].groupby("dataset")["dS"].mean().values
    print(f"  datasets = {len(A)} | mean gap = {A.mean():+.3f} | positive {(A>0).sum()}/{len(A)} | p = {wil(A):.4f}")

    print("\nPER DATASET (SHAP, Spearman, mean over learners; explor=True marks pilot datasets):")
    T = R[R.explainer == "shap"].groupby(["dataset", "explor"])[["S_seed", "S_samp", "dS", "dJ"]].mean().round(3)
    print(T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="8 models per condition, 1 partition (smoke test)")
    ap.add_argument("--synthetic", action="store_true", help="synthetic data, offline (implies --quick, writes results/smoke_results.csv)")
    ap.add_argument("--analyse-only", action="store_true", help="skip the experiment, only run the statistics on the CSV")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    if a.synthetic:
        a.quick = True
        OUT = os.path.join("results", "smoke_results.csv")
        if os.path.exists(OUT):
            os.remove(OUT)
    if a.quick:
        N_RUNS, N_MASTER = 8, 1
    if not a.analyse_only:
        main(load_synthetic() if a.synthetic else load_all())
    analyse()
