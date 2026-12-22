"""
cfshap_baseline.py
==================================================================
Core metrics and background-construction baselines for the
DenSHAP study (reconstructed module).

This module provides:
    - compute_iqr / iqr_scale      : IQR-normalised distance helpers
    - compute_shap_values          : TreeSHAP value function for a query
                                     against a given background set
    - counterfactual_ability (CA)  : alignment of the SHAP attribution
                                     vector with the direction toward the
                                     nearest opposite-class counterfactual,
                                     scaled to [0, 10]
    - plausibility                 : mean nearest-neighbour distance of a
                                     background instance to the training set
    - background_density_score (BDS): mean inverse LOF of a background set
    - CFSHAPEvaluator              : runs the four distance/label baselines
                                     (Shap-Train, Shap-D-Lab, Shap-D-Pred,
                                      CF-SHAP) with a shared model and a
                                      shared LOF estimator

Conventions (fixed to match the study's reported results):
    - CA is reported on a 0-10 scale: 10 * (1 + cos) / 2
    - BDS / plausibility are computed over the first 10 background rows
    - Distances are IQR-normalised Euclidean
"""

import numpy as np
import pandas as pd
import warnings
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings('ignore')

try:
    import shap
except Exception:  # pragma: no cover
    shap = None


# ─────────────────────────────────────────────
# IQR-normalised distance helpers
# ─────────────────────────────────────────────

def compute_iqr(X_train: np.ndarray) -> np.ndarray:
    """Per-feature interquartile range (Q75 - Q25) over the training set.

    A small floor (1e-6) avoids division by zero for constant features.
    """
    q75 = np.percentile(X_train, 75, axis=0)
    q25 = np.percentile(X_train, 25, axis=0)
    iqr = q75 - q25
    iqr = np.where(iqr < 1e-6, 1e-6, iqr)
    return iqr


def iqr_scale(X: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    """Scale features by the per-feature IQR so Euclidean distance is
    comparable across features of different magnitude."""
    return np.asarray(X, dtype=np.float64) / iqr


# ─────────────────────────────────────────────
# SHAP value function
# ─────────────────────────────────────────────

def compute_shap_values(model, x: np.ndarray, background: np.ndarray,
                        model_type: str = 'tree') -> np.ndarray:
    """Return the SHAP attribution vector for a single query x, computed
    with the given background set as the reference distribution.

    Uses the interventional (marginal) TreeSHAP value function for tree
    ensembles, which is the setting CF-SHAP and DenSHAP operate in.
    Returns the attribution vector for the positive class.
    """
    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    background = np.asarray(background, dtype=np.float64)

    if model_type == 'tree':
        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation='interventional',
            model_output='probability',
        )
        sv = explainer.shap_values(x, check_additivity=False)
    else:
        explainer = shap.Explainer(model.predict_proba, background)
        sv = explainer(x).values

    sv = _positive_class_vector(sv)
    return sv.reshape(-1)


def _positive_class_vector(sv) -> np.ndarray:
    """Normalise the many shapes TreeExplainer may return into a single
    1-D attribution vector for the positive class."""
    sv = np.asarray(sv)
    # list of arrays (one per class)
    if isinstance(sv, list):
        sv = np.asarray(sv[-1])
    # (n_classes, n_samples, n_features)
    if sv.ndim == 3:
        sv = sv[-1]
    # (n_samples, n_features) -> first (only) sample
    if sv.ndim == 2:
        sv = sv[0]
    return np.asarray(sv, dtype=np.float64).reshape(-1)


# ─────────────────────────────────────────────
# Counterfactual alignment (CA)
# ─────────────────────────────────────────────

def _nearest_opposite(x, X_train, y_train, model, query_label, iqr):
    """Index of the nearest training instance whose model prediction is the
    opposite class of the query (the query's counterfactual anchor)."""
    y_pred = model.predict(X_train)
    opp_mask = (y_pred != query_label)
    if not np.any(opp_mask):
        opp_mask = (y_train != query_label)
    if not np.any(opp_mask):
        return None
    X_opp = X_train[opp_mask]
    d = np.linalg.norm(
        iqr_scale(X_opp, iqr) - iqr_scale(x.reshape(1, -1), iqr), axis=1
    )
    j = np.argmin(d)
    opp_indices = np.where(opp_mask)[0]
    return opp_indices[j]


def counterfactual_ability(x, sv, X_train, y_train, model, query_label,
                           iqr, top_k_list, failure_penalty=10.0) -> dict:
    """Counterfactual alignment, reported on a 0-10 scale.

    For the top-k features (by |SHAP|), measure the cosine similarity
    between the SHAP attribution restricted to those features and the
    direction from the query toward its nearest opposite-class
    counterfactual, then map cos in [-1, 1] to [0, 10] via
    10 * (1 + cos) / 2. Higher means the explanation points toward the
    change that flips the prediction.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    sv = np.asarray(sv, dtype=np.float64).reshape(-1)

    cf_idx = _nearest_opposite(x, X_train, y_train, model, query_label, iqr)
    if cf_idx is None:
        return {k: float(failure_penalty) for k in top_k_list}

    cf = np.asarray(X_train[cf_idx], dtype=np.float64).reshape(-1)
    # Direction toward the counterfactual, IQR-normalised
    direction = (cf - x) / iqr

    order = np.argsort(-np.abs(sv))  # features by descending |SHAP|
    out = {}
    for k in top_k_list:
        idx = order[:k]
        a = sv[idx]
        b = direction[idx]
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            out[k] = 5.0  # undefined direction -> neutral midpoint
        else:
            cos = float(np.dot(a, b) / (na * nb))
            cos = max(-1.0, min(1.0, cos))
            out[k] = 10.0 * (1.0 + cos) / 2.0
    return out


# ─────────────────────────────────────────────
# Plausibility
# ─────────────────────────────────────────────

def plausibility(bg_row: np.ndarray, X_train: np.ndarray,
                 iqr: np.ndarray = None) -> float:
    """Nearest-neighbour distance from a background instance to the
    training set. Lower means the instance sits closer to observed data.

    When iqr is supplied the distance is IQR-normalised (the setting used
    for the CF-SHAP vs DenSHAP comparison); otherwise it is raw Euclidean.
    """
    bg_row = np.asarray(bg_row, dtype=np.float64).reshape(1, -1)
    X = np.asarray(X_train, dtype=np.float64)
    if iqr is not None:
        diff = iqr_scale(X, iqr) - iqr_scale(bg_row, iqr)
    else:
        diff = X - bg_row
    d = np.linalg.norm(diff, axis=1)
    # exclude self-match (distance ~0) if the row is itself in X_train
    d_sorted = np.sort(d)
    for val in d_sorted:
        if val > 1e-9:
            return float(val)
    return float(d_sorted[0])


# ─────────────────────────────────────────────
# Background Density Score (BDS)
# ─────────────────────────────────────────────

def background_density_score(background: np.ndarray, lof_estimator) -> float:
    """Mean inverse LOF of a background set: BDS(B) = mean_i 1/LOF(x_i).

    Higher means the background is drawn from denser, more representative
    regions of the feature space.
    """
    bg = np.asarray(background, dtype=np.float64)
    if len(bg) == 0:
        return float('nan')
    inv = []
    for row in bg:
        lof = lof_estimator.score(row)
        inv.append(1.0 / max(lof, 1e-6))
    return float(np.mean(inv))


# ─────────────────────────────────────────────
# Background selectors for the four CF-SHAP-family baselines
# ─────────────────────────────────────────────

def _bg_shap_train(x, X_train, y_train, y_pred_train, query_label, iqr, k, rng):
    """Random sample from the full training distribution."""
    n = min(k, len(X_train))
    idx = rng.choice(len(X_train), size=n, replace=False)
    return X_train[idx]


def _bg_shap_d_lab(x, X_train, y_train, y_pred_train, query_label, iqr, k, rng):
    """Random sample from instances with the opposite GROUND-TRUTH label."""
    mask = (y_train != query_label)
    X_opp = X_train[mask]
    if len(X_opp) == 0:
        return _bg_shap_train(x, X_train, y_train, y_pred_train,
                              query_label, iqr, k, rng)
    n = min(k, len(X_opp))
    idx = rng.choice(len(X_opp), size=n, replace=False)
    return X_opp[idx]


def _bg_shap_d_pred(x, X_train, y_train, y_pred_train, query_label, iqr, k, rng):
    """Random sample from instances with the opposite MODEL-PREDICTED label."""
    mask = (y_pred_train != query_label)
    X_opp = X_train[mask]
    if len(X_opp) == 0:
        return _bg_shap_d_lab(x, X_train, y_train, y_pred_train,
                              query_label, iqr, k, rng)
    n = min(k, len(X_opp))
    idx = rng.choice(len(X_opp), size=n, replace=False)
    return X_opp[idx]


def _bg_cf_shap(x, X_train, y_train, y_pred_train, query_label, iqr, k, rng):
    """CF-SHAP: the k nearest opposite-PREDICTED instances by
    IQR-normalised Euclidean distance (distance only)."""
    mask = (y_pred_train != query_label)
    X_opp = X_train[mask]
    if len(X_opp) == 0:
        return _bg_shap_d_lab(x, X_train, y_train, y_pred_train,
                              query_label, iqr, k, rng)
    n = min(k, len(X_opp))
    nn = NearestNeighbors(n_neighbors=n, metric='euclidean')
    nn.fit(iqr_scale(X_opp, iqr))
    _, ind = nn.kneighbors(iqr_scale(x.reshape(1, -1), iqr))
    return X_opp[ind[0]]


_BASELINES = {
    'SHAP_TRAIN':  _bg_shap_train,
    'SHAP_D_LAB':  _bg_shap_d_lab,
    'SHAP_D_PRED': _bg_shap_d_pred,
    'CF_SHAP':     _bg_cf_shap,
}


# ─────────────────────────────────────────────
# CFSHAPEvaluator — runs the four baselines
# ─────────────────────────────────────────────

class CFSHAPEvaluator:
    """Evaluates the four background baselines (Shap-Train, Shap-D-Lab,
    Shap-D-Pred, CF-SHAP) under a shared model and a shared LOF estimator.

    Produces, per query, for each method M:
        {M}_CA_top{1,2,3,5}, {M}_plausibility, {M}_bds
    plus difficulty_group / alpha / lof_score (from the shared estimator)
    and CF_SHAP_knn_success. BDS and plausibility use the first 10
    background rows, matching the DenSHAP pipeline.
    """

    def __init__(self, model, X_train, y_train, k_neighbors=100,
                 model_type='tree', top_k_list=(1, 2, 3, 5),
                 failure_penalty=10.0, random_state=42,
                 lof_estimator=None, bds_top=10):
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.k = k_neighbors
        self.model_type = model_type
        self.top_k_list = list(top_k_list)
        self.failure_penalty = failure_penalty
        self.iqr = compute_iqr(X_train)
        self.y_pred_train = model.predict(X_train)
        self.lof_est = lof_estimator
        self.bds_top = bds_top
        self.rng = np.random.RandomState(random_state)
        np.random.seed(random_state)

    def _evaluate_single(self, x, query_label):
        row = {}
        if self.lof_est is not None:
            row['lof_score'] = self.lof_est.score(x)
            row['alpha'] = self.lof_est.alpha(x)
            row['difficulty_group'] = self.lof_est.difficulty_group(x)

        for name, selector in _BASELINES.items():
            bg = selector(x, self.X_train, self.y_train, self.y_pred_train,
                          query_label, self.iqr, self.k, self.rng)

            if name == 'CF_SHAP':
                row['CF_SHAP_knn_success'] = bool(len(bg) >= self.k)

            if len(bg) == 0:
                for k in self.top_k_list:
                    row[f'{name}_CA_top{k}'] = self.failure_penalty
                row[f'{name}_plausibility'] = np.nan
                row[f'{name}_bds'] = np.nan
                continue

            try:
                sv = compute_shap_values(self.model, x, bg, self.model_type)
                ca = counterfactual_ability(
                    x, sv, self.X_train, self.y_train, self.model,
                    query_label, self.iqr, self.top_k_list,
                    self.failure_penalty)
            except Exception:
                ca = {k: self.failure_penalty for k in self.top_k_list}
            for k in self.top_k_list:
                row[f'{name}_CA_top{k}'] = ca.get(k, self.failure_penalty)

            bg_head = bg[:min(self.bds_top, len(bg))]
            pl = [plausibility(r, self.X_train, iqr=self.iqr) for r in bg_head]
            row[f'{name}_plausibility'] = float(np.mean(pl))

            if self.lof_est is not None:
                row[f'{name}_bds'] = background_density_score(
                    bg_head, self.lof_est)
            else:
                row[f'{name}_bds'] = np.nan

        return row

    def evaluate(self, X_eval, y_eval_pred, verbose=True):
        records = []
        n = len(X_eval)
        for i, (x, label) in enumerate(zip(X_eval, y_eval_pred)):
            if verbose and i % 50 == 0:
                print(f'  [{i+1:>5}/{n}] CF-SHAP baselines...', end='\r')
            records.append(self._evaluate_single(
                np.asarray(x, dtype=np.float64), int(label)))
        if verbose:
            print(f'  [{n}/{n}] done.                              ')
        return pd.DataFrame(records)

    def summary(self, results_df):
        rows = []
        groups = ['Total']
        if 'difficulty_group' in results_df.columns:
            groups += ['Easy', 'Medium', 'Hard']
        for method in ['SHAP_TRAIN', 'SHAP_D_LAB', 'SHAP_D_PRED', 'CF_SHAP']:
            df = results_df
            row = {'Method': method}
            for k in self.top_k_list:
                col = f'{method}_CA_top{k}'
                if col in df.columns:
                    row[f'CA_top{k}'] = df[col].mean()
            if f'{method}_plausibility' in df.columns:
                row['Plausibility'] = df[f'{method}_plausibility'].mean()
            if f'{method}_bds' in df.columns:
                row['BDS'] = df[f'{method}_bds'].mean()
            rows.append(row)
        return pd.DataFrame(rows).set_index('Method')
