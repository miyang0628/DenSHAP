"""
data_loader_newdomains.py
==================================================================
Loaders for the six additional domains, following the same contract
as data_loader.py (returns X_train, X_test, y_train, y_test,
feature_names), with an 80/20 stratified split at random_state=42.

Preprocessing policy (fixed for this study):
    - Categorical features: one-hot encoding (information preserved)
    - Missing values: per-feature median (numeric) / dropped rows only
      where a target is missing
    - No standard scaling (IQR normalisation is applied at distance time)
    - corporate_rating target: Investment grade (>= BBB-) vs Speculative
    - compas: standard ProPublica filtering; protected attributes
      (race) are EXCLUDED from the model features and returned
      separately for fairness analysis only
    - Engineered/injected helper columns in the raw parquet exports
      (VIP, AGE_YEARS, SEX_STD, EDU_STD) are dropped to avoid leakage
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Helper columns injected into the raw exports — always dropped
_INJECTED = ['VIP', 'AGE_YEARS', 'SEX_STD', 'EDU_STD']


def _sanitize(df):
    df.columns = [str(c).strip().replace(' ', '_') for c in df.columns]
    return df


def _finalize(df, target_col, drop_cols, onehot_cols, random_state=RANDOM_STATE):
    """Shared tail: build X (one-hot + numeric median impute), y, split."""
    y = df[target_col].values.astype(int)
    feat_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    if target_col in feat_df.columns:
        feat_df = feat_df.drop(columns=[target_col])

    onehot_cols = [c for c in onehot_cols if c in feat_df.columns]
    if onehot_cols:
        feat_df = pd.get_dummies(feat_df, columns=onehot_cols, dummy_na=False)

    # any remaining object columns -> one-hot as a safety net
    obj = feat_df.select_dtypes(include=['object']).columns.tolist()
    if obj:
        feat_df = pd.get_dummies(feat_df, columns=obj, dummy_na=False)

    feat_df = feat_df.apply(pd.to_numeric, errors='coerce')
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True))
    feat_df = feat_df.astype(np.float64)

    feature_names = [str(c) for c in feat_df.columns]
    X = feat_df.values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state, stratify=y)
    print(f'  Train: {X_tr.shape} | Test: {X_te.shape} | '
          f'features: {len(feature_names)} | minority: {y.mean():.3f}')
    return X_tr, X_te, y_tr, y_te, feature_names


# ─────────────────────────────────────────────
def load_taiwan(path):
    """Taiwan credit-card default (UCI). Target: DEFAULT."""
    df = _sanitize(pd.read_csv(path))
    drop = _INJECTED + ['SEX_STD']
    return _finalize(df, 'DEFAULT', drop, onehot_cols=[])


def load_gmsc(path):
    """Give Me Some Credit. Target: DEFAULT (serious delinquency in 2 yrs)."""
    df = _sanitize(pd.read_csv(path))
    return _finalize(df, 'DEFAULT', _INJECTED, onehot_cols=[])


def load_adult(path, reduce_dim=True):
    """Adult / Census Income (fairness benchmark). Target: HIGH_INCOME.
    'income' is the raw label text and is dropped to avoid leakage.

    With reduce_dim=True (default) the one-hot dimensionality is kept
    manageable by (i) collapsing native-country to US vs non-US, since it is
    dominated by one category (~90% United-States), and (ii) dropping the
    redundant 'education' string in favour of its numeric equivalent
    'education-num'. These are standard, defensible Adult preprocessing
    choices and keep LOF/IQR distances meaningful in a lower-dimensional
    space; set reduce_dim=False to one-hot every category."""
    df = _sanitize(pd.read_csv(path))
    drop = _INJECTED + ['income', 'fnlwgt']  # fnlwgt is a survey weight, not predictive
    onehot = ['workclass', 'education', 'marital-status', 'occupation',
              'relationship', 'race', 'sex', 'native-country']

    if reduce_dim:
        nc = 'native-country' if 'native-country' in df.columns else 'native_country'
        if nc in df.columns:
            df[nc] = (df[nc].astype(str).str.strip() == 'United-States').map(
                {True: 'US', False: 'NonUS'})
        if 'education' in df.columns and (
                'education-num' in df.columns or 'education_num' in df.columns):
            drop.append('education')
            onehot = [c for c in onehot if c != 'education']

    onehot = [c for c in onehot if c in df.columns]
    return _finalize(df, 'HIGH_INCOME', drop, onehot_cols=onehot)


def load_credit_risk(path):
    """Credit risk dataset. Target: loan_status (1 = default)."""
    df = _sanitize(pd.read_csv(path))
    onehot = ['person_home_ownership', 'loan_intent', 'loan_grade',
              'cb_person_default_on_file']
    return _finalize(df, 'loan_status', drop_cols=[], onehot_cols=onehot)


def load_corporate(path):
    """Corporate credit rating. Target: Investment grade vs Speculative.
    Investment grade = rating >= BBB (i.e. AAA, AA, A, BBB)."""
    df = _sanitize(pd.read_csv(path))
    inv = {'AAA', 'AA', 'A', 'BBB'}
    df['target'] = df['Rating'].astype(str).str.strip().isin(inv).astype(int)
    drop = ['Rating', 'Name', 'Symbol', 'Rating_Agency_Name', 'Date']
    onehot = ['Sector']
    return _finalize(df, 'target', drop, onehot_cols=onehot)


def load_compas(path):
    """COMPAS recidivism (fairness benchmark). Target: two_year_recid.
    Standard ProPublica filtering. Protected attribute 'race' is EXCLUDED
    from features and returned separately for fairness analysis.

    Returns the usual 5-tuple PLUS a dict with protected-attribute arrays
    aligned to the test split (race_test, sex_test) for Hard-group fairness
    diagnostics.
    """
    df = _sanitize(pd.read_csv(path))
    # ProPublica filtering
    df = df[(df['days_b_screening_arrest'] <= 30) &
            (df['days_b_screening_arrest'] >= -30) &
            (df['is_recid'] != -1) &
            (df['c_charge_degree'] != 'O') &
            (df['score_text'] != 'N/A')].copy()

    target = 'two_year_recid'
    # Modeling features (no protected attributes, no leakage columns)
    model_feats = ['age', 'priors_count', 'juv_fel_count', 'juv_misd_count',
                   'juv_other_count', 'c_charge_degree', 'sex']
    protected = df['race'].astype(str).values
    sex_arr = df['sex'].astype(str).values

    sub = df[model_feats + [target]].copy()
    onehot = ['c_charge_degree', 'sex']

    # Build with aligned protected attributes through the same split
    y = sub[target].values.astype(int)
    feat_df = sub.drop(columns=[target])
    feat_df = pd.get_dummies(feat_df, columns=onehot, dummy_na=False)
    feat_df = feat_df.apply(pd.to_numeric, errors='coerce')
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True)).astype(np.float64)
    feature_names = [str(c) for c in feat_df.columns]
    X = feat_df.values

    idx = np.arange(len(X))
    Xtr, Xte, ytr, yte, itr, ite = train_test_split(
        X, y, idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f'  Train: {Xtr.shape} | Test: {Xte.shape} | '
          f'features: {len(feature_names)} | minority: {y.mean():.3f}')
    fairness = {'race_test': protected[ite], 'sex_test': sex_arr[ite]}
    return Xtr, Xte, ytr, yte, feature_names, fairness


NEW_DOMAINS = {
    'taiwan':       load_taiwan,
    'gmsc':         load_gmsc,
    'adult':        load_adult,
    'credit_risk':  load_credit_risk,
    'corporate':    load_corporate,
    'compas':       load_compas,
}
