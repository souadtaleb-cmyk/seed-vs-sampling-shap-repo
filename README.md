# Seed or sample? Seed variation versus training-sample variation in SHAP explanations of tree ensembles

Code and results for the paper on the stability of SHAP explanations when a clinical prediction model is retrained.
The experiments compare two sources of change in a retrained model while holding the explained rows and the training size fixed:

* **seed condition**: the training set is fixed, only the random seed of the learner changes;
* **sampling condition**: the seed is fixed, the training sample changes.

Stability is the mean Spearman correlation (and the mean Jaccard index of the top five features) between the importance
vectors of all 435 pairs of 30 models. The gap is the value in the seed condition minus the value in the sampling condition.

A second, crossed design (10 training samples x 10 seeds per dataset and learner) splits the variance of feature importance into a sample part, a seed part and an interaction/residual part with a two-way random-effects ANOVA, and gives the variance ratio R = (V_sample + V_resid) / (V_seed + V_resid).

## Contents

| File | What it does |
|---|---|
| `confirmatory_experiment.py` | Main experiment: 18 public datasets, 4 learners (XGBoost, LightGBM, Random Forest, Extra Trees), 2 explanations (TreeSHAP, permutation importance), and all statistical tests of the paper. Gives Tables 1 to 3 and the numbers of the Results section. |
| `pilot_experiment.py` | First version of the comparison (6 datasets, XGBoost and Random Forest, SHAP only) that led to the hypothesis. |
| `sensitivity_analysis.py` | Effect of the amount of internal randomness of the learner (XGBoost subsampling, Random Forest `max_features`) on the six pilot datasets. |
| `vc_decomposition.py` | Crossed seed-by-sample design and variance components (K = S = 10, 18 datasets, 4 learners = 72 cells). Writes `results/vc_results.csv`, resumes after an interruption, and prints the summary used in the paper (share of cells with R > 1, rank correlation of log R with the gap, shares by learner). |
| `make_figure1.py` | Draws Figure 1 from `results/per_dataset_summary.csv`. |
| `results/confirmatory_run_log.txt` | Console output of the confirmatory run reported in the paper (SHAP Spearman per dataset and learner, all tests, per-dataset table). The raw `ext_results.csv` written by the script was not kept; running the script recreates it. |
| `results/vc_results.csv` | Output of the reported crossed run: 72 rows (dataset x learner) with n, p, the three variance shares, R, the mean Spearman correlation between seeds at a fixed sample (`S_seed`) and between samples at a fixed seed (`S_samp`), and their difference (`gap`). Figure 2 and Tables 4 to 6 of the paper come from this file. |
| `results/per_dataset_summary.csv` | Values of Table 2 (per dataset, averaged over the four learners). |
| `requirements.txt` | Python packages. |

## How to run

```bash
pip install -r requirements.txt

# quick offline check on synthetic data (a few minutes, no internet needed)
python confirmatory_experiment.py --synthetic

# statistics from results/ext_results.csv (seconds; the file is created by a full run)
python confirmatory_experiment.py --analyse-only

# full confirmatory run (needs internet, several hours on a CPU; see below)
python confirmatory_experiment.py

# Figure 1
python make_figure1.py

# variance decomposition (crossed design)
python vc_decomposition.py --synthetic      # offline smoke test, a few minutes
python vc_decomposition.py --analyse-only    # summary of the reported run, from results/vc_results.csv
python vc_decomposition.py                   # full run, resumes from results/vc_results.csv
```

The full run resumes automatically: pairs of (dataset, learner) already present in `results/ext_results.csv` are skipped,
so the script can be started again after an interruption. To recompute everything, delete that file first.
Note that `--analyse-only` reads whatever is in `results/ext_results.csv`; this file is created by a full run and is not stored in the repository (see `results/confirmatory_run_log.txt` for the output of the run reported in the paper).

`python confirmatory_experiment.py --quick` uses 8 models per condition and one partition (smoke test on real data).

## Run time

The full confirmatory run took more than five hours in a Google Colab CPU session. Random Forest and Extra Trees with
permutation importance are the slow part. The pilot and the sensitivity analysis take about one to a few hours each. The crossed design (72 cells of 100 models each, with TreeSHAP on every model) took many hours on a Colab CPU, mostly for the three datasets with 2000 to 3000 rows; use `--quick` for a short check.

## Data

All datasets are public and downloaded at run time from the UCI Machine Learning Repository (through `ucimlrepo` or the
zip files), OpenML, or scikit-learn. Nothing is stored in this repository. Identifiers:

| Role | Datasets (UCI id unless stated) |
|---|---|
| Pilot (6) | Pima diabetes (OpenML "diabetes"), Heart (45), BreastCancer (scikit-learn), Hepatitis (46), Cervical (383), Arrhythmia (5) |
| Confirmatory (12) | ILPD (225), CKD (336), HeartFailure (519), EarlyDiabetes (529), ThoracicSurgery (277), BreastCancerOrig (15), BreastCancerLjubljana (14), Cardiotocography (193, target NSP), SPECT (95), SPECTF (96), sick (OpenML), hypothyroid (OpenML) |

Inclusion rules, fixed before the confirmatory run: at least 150 rows, at least 25 cases in the smaller class, at least 8
features after encoding. Datasets with more than 3000 rows are subsampled to 3000 (stratified). Preprocessing
(one-hot encoding, median imputation, removal of constant and identifier-like columns, less frequent class coded 1) is in
`_clean` and is applied to the full dataset before splitting, identically in both conditions.

Two candidate datasets (Parkinsons, id 174, and DR_Debrecen, id 329) were planned but did not load in the original run
because of duplicate column names in the downloaded tables. They were not added afterwards, and the code is left as it
was in the run that produced the paper's numbers. Three other candidates (MammoMass, Vertebral, mammography) are skipped
by the inclusion rule on the number of features.

## Reproducibility notes

* All random states are fixed (master partitions 0 and 1, seeds 0 to 29, permutation seed 0, bootstrap seed 0).
* A second full run of the confirmatory experiment gave the same numbers as the first.
* The crossed design uses master partition 0 only. Importances are relative (mean absolute SHAP divided by the sum over features). Variance components are classical ANOVA estimates truncated at zero. R and the gap are computed from the same models, so their correlation is partly built in; the paper says so.
* `results/vc_results.csv` is the file produced by the reported run; `python vc_decomposition.py --analyse-only` reproduces the numbers quoted in the paper (R > 1 in 65 of 72 cells, rank correlation 0.78 over datasets, mean shares 71 / 11 / 19 %).
* Results can still change slightly with other versions of `shap`, `xgboost`, `lightgbm` or `scikit-learn`, or if
  the repositories change the files they serve. The code was tested offline on synthetic data with
  Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9, xgboost 3.4, lightgbm 4.7, shap 0.54.
* The primary hypothesis (SHAP, Spearman, mean of the four learners per dataset, one-sided exact Wilcoxon test over the
  twelve confirmatory datasets, alpha 0.05) was written down after the pilot and before the confirmatory datasets were
  computed. No protocol was registered.

## License

MIT, see `LICENSE`.
