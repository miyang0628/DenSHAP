"""
run_newdomains.py
==================================================================
Experiment engine for the six additional domains. Reuses the
reconstructed cfshap_baseline, denshap, and dhace modules so the
metric definitions are identical to the main study.

For each domain:
    1. Load + preprocess (one-hot categoricals; see data_loader_newdomains)
    2. Tune XGBoost via Optuna (30 trials, 3-fold CV, AUC) and cache
    3. Build shared LOF estimator (k_lof=20)
    4. Evaluate CF-SHAP family (4 baselines) + DenSHAP
    5. Save per-query CSVs, summary, by-group BDS, and a one-row record
       to results/tables/

Config fixed to match the main study.
"""

import sys, os, time, json
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
TABLES = os.path.join(ROOT, 'results', 'tables')
MODELS = os.path.join(ROOT, 'results', 'models')
os.makedirs(TABLES, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

from dhace import LOFDifficultyEstimator
from cfshap_baseline import CFSHAPEvaluator
from denshap import DenSHAPPipeline
from data_loader_newdomains import (
    load_taiwan, load_gmsc, load_adult, load_credit_risk,
    load_corporate, load_compas)
from scipy.stats import wilcoxon

RS = 42
EVAL_N = 1000
GMSC_SAMPLE = 20000
ADULT_SAMPLE = 15000   # memory-safe subsample for the high-dimensional Adult one-hot
TRAIN_SUBSAMPLE = {'gmsc': GMSC_SAMPLE, 'adult': ADULT_SAMPLE}

DOMAIN_SPECS = {
    'taiwan':      (load_taiwan,      f'{DATA}/_taiwan_raw.csv'),
    'gmsc':        (load_gmsc,        f'{DATA}/_gmsc_raw.csv'),
    'adult':       (load_adult,       f'{DATA}/_adult_raw.csv'),
    'credit_risk': (load_credit_risk, f'{DATA}/_credit_risk_raw.csv'),
    'corporate':   (load_corporate,   f'{DATA}/_corporate_raw.csv'),
    'compas':      (load_compas,      f'{DATA}/_compas_raw.csv'),
}


def _subsample_train(X, y, n, rs=RS):
    """Balanced subsample to n (used only for very large gmsc)."""
    if len(X) <= n:
        return X, y
    rng = np.random.RandomState(rs)
    per = n // 2
    out = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        take = min(per, len(idx))
        out.append(rng.choice(idx, take, replace=False))
    sel = np.concatenate(out)
    rng.shuffle(sel)
    return X[sel], y[sel]


def tune_xgb(X, y, n_trials=30, cv=3, rs=RS, cv_jobs=-1, xgb_threads=0):
    def obj(trial):
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 8),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            gamma=trial.suggest_float('gamma', 0.0, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            eval_metric='logloss', random_state=rs, verbosity=0,
            n_jobs=(xgb_threads if xgb_threads else None))
        m = XGBClassifier(**params)
        cvs = StratifiedKFold(n_splits=cv, shuffle=True, random_state=rs)
        # cv_jobs=1 runs folds sequentially (memory-safe for high-dim data)
        return cross_val_score(m, X, y, cv=cvs, scoring='roc_auc', n_jobs=cv_jobs).mean()
    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=rs))
    study.optimize(obj, n_trials=n_trials, show_progress_bar=False)
    bp = study.best_params
    bp.update(dict(eval_metric='logloss', random_state=rs, verbosity=0))
    return bp, study.best_value


def run_domain(name, k_lof=20, eval_n=EVAL_N, verbose=True):
    fn, path = DOMAIN_SPECS[name]
    out = fn(path)
    if len(out) == 6:
        X_tr, X_te, y_tr, y_te, feats, fairness = out
    else:
        X_tr, X_te, y_tr, y_te, feats = out
        fairness = None

    if name in TRAIN_SUBSAMPLE:
        X_tr, y_tr = _subsample_train(X_tr, y_tr, TRAIN_SUBSAMPLE[name])

    # Model: Optuna tune + cache
    mp = os.path.join(MODELS, f'{name}_model.joblib')
    pp = os.path.join(MODELS, f'{name}_params.joblib')
    if os.path.exists(mp) and os.path.exists(pp):
        model = joblib.load(mp); best = joblib.load(pp)
    else:
        # High-dimensional Adult: tune sequentially (cv folds and XGBoost both
        # single-threaded) to stay within memory on a small machine.
        if name == 'adult':
            best, cvauc = tune_xgb(X_tr, y_tr, cv_jobs=1, xgb_threads=2)
        else:
            best, cvauc = tune_xgb(X_tr, y_tr)
        model = XGBClassifier(**best); model.fit(X_tr, y_tr)
        joblib.dump(model, mp); joblib.dump(best, pp)

    y_pred_te = model.predict(X_te)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])

    # Stratified eval selection (match run_experiment.py logic)
    np.random.seed(RS)
    n = min(eval_n, len(X_te))
    i0 = np.where(y_pred_te == 0)[0]; i1 = np.where(y_pred_te == 1)[0]
    n0 = min(n // 2, len(i0)); n1 = min(n - n0, len(i1))
    sel = np.concatenate([np.random.choice(i0, n0, replace=False),
                          np.random.choice(i1, n1, replace=False)])
    np.random.shuffle(sel)
    X_eval, y_eval = X_te[sel], y_pred_te[sel]

    ds = DenSHAPPipeline(model=model, X_train=X_tr, y_train=y_tr,
                         feature_names=feats, k_total=100, k_lof=k_lof,
                         p_low=25.0, p_high=75.0, temperature=1.0,
                         model_type='tree', top_k_list=[1, 2, 3, 5],
                         failure_penalty=10.0, random_state=RS)
    cf = CFSHAPEvaluator(model=model, X_train=X_tr, y_train=y_tr,
                         k_neighbors=100, model_type='tree',
                         top_k_list=[1, 2, 3, 5], failure_penalty=10.0,
                         random_state=RS, lof_estimator=ds.lof_est)

    cf_res = cf.evaluate(X_eval, y_eval, verbose=verbose)
    ds_res = ds.evaluate(X_eval, y_eval, verbose=verbose)

    # Save per-query
    kd = os.path.join(ROOT, 'results', 'tables', f'klof{k_lof}')
    os.makedirs(kd, exist_ok=True)
    cf_res.to_csv(f'{kd}/{name}_cfshap.csv', index=False)
    ds_res.to_csv(f'{kd}/{name}_denshap.csv', index=False)

    # By-group BDS + Wilcoxon
    rows = []
    lof_iqr = ds.lof_est._q_high - ds.lof_est._q_low
    for grp in ['Easy', 'Medium', 'Hard']:
        m = (ds_res['difficulty_group'] == grp).values
        if m.sum() == 0:
            continue
        cf_b = cf_res.loc[m, 'CF_SHAP_bds']
        ds_b = ds_res.loc[m, 'DenSHAP_bds']
        cf_mean, ds_mean = cf_b.mean(), ds_b.mean()
        delta = (ds_mean - cf_mean) / cf_mean * 100 if cf_mean > 0 else np.nan
        # one-sided Wilcoxon DenSHAP > CF
        try:
            paired = pd.DataFrame({'cf': cf_b.values, 'ds': ds_b.values}).dropna()
            diff = paired['ds'] - paired['cf']
            diff = diff[diff != 0]
            p = wilcoxon(paired['ds'], paired['cf'], alternative='greater').pvalue \
                if len(diff) > 0 else np.nan
        except Exception:
            p = np.nan
        rows.append(dict(dataset=name, group=grp, n=int(m.sum()),
                         CF_SHAP_BDS=round(cf_mean, 4),
                         DenSHAP_BDS=round(ds_mean, 4),
                         Delta_pct=round(delta, 4), p_value=p,
                         LOF_IQR=round(lof_iqr, 4)))
    by_group = pd.DataFrame(rows)
    by_group.to_csv(f'{kd}/{name}_bds_by_group.csv', index=False)

    # Overall summary row
    summary = dict(
        dataset=name, n_train=len(X_tr), n_features=X_tr.shape[1],
        minority=round(float(y_tr.mean()), 3), test_auc=round(float(auc), 4),
        LOF_IQR=round(float(lof_iqr), 4),
        CF_SHAP_BDS=round(cf_res['CF_SHAP_bds'].mean(), 4),
        DenSHAP_BDS=round(ds_res['DenSHAP_bds'].mean(), 4),
        ShapTrain_BDS=round(cf_res['SHAP_TRAIN_bds'].mean(), 4),
        CF_SHAP_CA1=round(cf_res['CF_SHAP_CA_top1'].mean(), 4),
        DenSHAP_CA1=round(ds_res['DenSHAP_CA_top1'].mean(), 4),
        ShapTrain_CA1=round(cf_res['SHAP_TRAIN_CA_top1'].mean(), 4),
        CF_SHAP_plaus=round(cf_res['CF_SHAP_plausibility'].mean(), 4),
        DenSHAP_plaus=round(ds_res['DenSHAP_plausibility'].mean(), 4),
        DenSHAP_validity=round(ds_res['DenSHAP_validity'].mean(), 4),
    )

    # Fairness (compas): Hard-group racial composition vs overall
    if fairness is not None:
        race_eval = fairness['race_test'][sel]
        hard_mask = (ds_res['difficulty_group'] == 'Hard').values
        fair_rows = []
        races = pd.Series(race_eval)
        overall = races.value_counts(normalize=True)
        hard = pd.Series(race_eval[hard_mask]).value_counts(normalize=True)
        for r in overall.index:
            fair_rows.append(dict(race=r,
                                  overall_pct=round(float(overall.get(r, 0))*100, 2),
                                  hard_pct=round(float(hard.get(r, 0))*100, 2)))
        pd.DataFrame(fair_rows).to_csv(f'{kd}/{name}_fairness.csv', index=False)

    return summary, by_group, cf_res, ds_res
