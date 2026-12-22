# DenSHAP: Density-Aware Background Construction for Counterfactual Shapley Explanations

This repository contains the code, data loaders, and experiment notebooks for
**DenSHAP**, a density-aware method for constructing the background dataset used
in counterfactual Shapley explanations, together with the **Background Density
Score (BDS)**, a generator-independent metric for background quality.

> **Anonymous submission.** This repository is anonymised for double-blind peer
> review. Author names, affiliations, and institution-identifying information
> have been removed.

## Method in brief

Given a query instance, DenSHAP selects background instances from the pool of
opposite-predicted training instances by weighting each candidate with both its
proximity to the query and the inverse of its Local Outlier Factor (LOF):

```
w(x_i) ∝ exp(-d(x, x_i) / σ) × 1 / LOF(x_i)
```

The first term favours near neighbours (as in CF-SHAP); the second favours
neighbours in dense regions, down-weighting local outliers. BDS is the mean
inverse LOF of the selected background and measures how representative it is of
the dense structure of the feature space.

## Repository structure

```
.
├── data/                 # input datasets (place raw files here)
├── notebooks/
│   ├── 01_run_new_domains.ipynb   # run DenSHAP vs baselines on all domains
│   └── 02_make_figures.ipynb      # grayscale figures (png + pdf, 600 dpi)
├── src/
│   ├── cfshap_baseline.py         # metrics (CA, BDS, plausibility) + 4 baselines
│   ├── denshap.py                 # DenSHAP LOF-weighted selection pipeline
│   ├── dhace.py                   # LOF difficulty estimator (alpha, groups)
│   ├── data_loader.py             # loaders for the original three datasets
│   ├── data_loader_newdomains.py  # loaders for the six additional domains
│   ├── run_newdomains.py          # single-domain experiment engine
│   └── run_all_newdomains.py      # batch runner (all domains)
└── results/
    ├── figures/          # generated figures (.png + .pdf, 600 dpi)
    └── tables/           # per-query CSVs, by-group BDS, summaries
```

## Datasets

The study evaluates DenSHAP across domains spanning consumer credit, corporate
finance, income prediction, and criminal-justice risk assessment. Public
datasets are used throughout; place the raw files under `data/` using the file
names expected by the loaders in `src/data_loader_newdomains.py`.

| Domain | Task | Target |
|---|---|---|
| Taiwan credit | credit-card default | `DEFAULT` |
| GMSC | serious delinquency (2 yr) | `DEFAULT` |
| Adult / Census Income | income > 50K (fairness benchmark) | `HIGH_INCOME` |
| Credit Risk | loan default | `loan_status` |
| Corporate Rating | investment vs speculative grade | derived from `Rating` |
| COMPAS | two-year recidivism (fairness benchmark) | `two_year_recid` |

**Preprocessing policy.** Categorical features are one-hot encoded; numeric
missing values are median-imputed; no standard scaling is applied (distances are
IQR-normalised at computation time). For Corporate Rating, the multi-class rating
is binarised into investment grade (>= BBB) vs speculative. For COMPAS, standard
ProPublica filtering is applied and protected attributes (race) are **excluded
from the model features** and used only for fairness analysis of the Hard group.

## Results (Hard-group BDS, seed 42)

DenSHAP improves Hard-group Background Density Score over CF-SHAP on every domain
evaluated, with all gains significant at p < 1e-6 (one-sided Wilcoxon signed-rank
test). The benefit is concentrated in the Hard group and grows with query
difficulty (Easy < Medium < Hard) in all cases, replicating the pattern from the
original three datasets in four additional domains and two application areas
(corporate finance, criminal-justice risk).

| Domain | LOF IQR | Hard BDS (CF-SHAP → DenSHAP) | Δ | p-value |
|---|---|---|---|---|
| COMPAS | 0.110 | 0.786 → 0.974 | +23.8% | 1.6e-22 |
| Taiwan | 0.432 | 0.777 → 0.898 | +15.6% | 2.1e-13 |
| Corporate | 0.426 | 0.783 → 0.894 | +14.1% | 1.1e-08 |
| Adult | 0.143 | 0.854 → 0.940 | +10.0% | 4.1e-14 |
| Credit Risk | 0.182 | 0.866 → 0.945 | +9.0% | 2.2e-07 |
| GMSC | 0.166 | 0.896 → 0.941 | +5.0% | 2.3e-08 |

All six domains show a significant Hard-group BDS gain (p < 1e-6), and on every
domain the improvement grows monotonically from Easy to Medium to Hard. DenSHAP
achieves 100% validity on all domains and keeps CA comparable to CF-SHAP.
Evaluation used up to 600 stratified queries per domain (COMPAS 600; Taiwan, GMSC,
Credit Risk, Adult 300; Corporate 120, constrained by its small test set).

**Note on scale.** For GMSC and Adult a balanced training subsample is used
(20,000 and 15,000) to keep computation tractable; for Adult the one-hot
dimensionality is additionally reduced (native-country collapsed to US/non-US,
redundant `education` string dropped in favour of `education-num`), giving 51
features. These are standard, documented choices and do not change the direction of
the result. Running on the full data on a larger machine is straightforward via
`src/run_all_newdomains.py`.

## Reproducing the experiments

```bash
# 1. Install dependencies (versions below are those used in the study)
pip install -r requirements.txt

# 2. Run all domains (XGBoost, k_lof=20, seed=42, up to 1000 eval queries)
python src/run_all_newdomains.py
#    or open notebooks/01_run_new_domains.ipynb and run the single cell

# 3. Generate figures
#    open notebooks/02_make_figures.ipynb and run the single cell
```

Each domain tunes an XGBoost classifier via Optuna (30 trials, 3-fold stratified
CV, AUC objective), caches the fitted model, builds a shared LOF estimator
(`k_lof = 20`), and evaluates the four CF-SHAP-family baselines plus DenSHAP.
Outputs (per-query CSVs, by-group BDS with one-sided Wilcoxon p-values, and
overall summaries) are written to `results/tables/`.

## Configuration

| Parameter | Value |
|---|---|
| Background size `k` | 100 |
| LOF neighbourhood `k_lof` | 20 |
| Difficulty percentiles | 25 / 75 |
| Difficulty tertiles | Easy ≤ 0.33 < Medium ≤ 0.67 < Hard |
| Candidate pool | 5 × k |
| Train/test split | 80 / 20 stratified |
| Random seed | 42 |
| Classifier | XGBoost (Optuna-tuned) |

## Environment

| Library | Version |
|---|---|
| Python | 3.10 |
| scikit-learn | 1.5.2 |
| XGBoost | 1.7.5 |
| SHAP | 0.46.0 |
| Optuna | 4.5.0 |
| pandas | 2.x |
| NumPy | 1.26.4 |

## License

Released for peer review. A license will be attached upon publication.
