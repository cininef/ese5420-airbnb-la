"""Shared data, split, folds, preprocessing and evaluation for every model.

Every model (ridge, kNN, random forest) MUST use these so that all comparisons
share the same frozen test hosts, the same 5 host-grouped folds and the same
paired bootstrap. Usage:
    from common import load_split, preprocessor, cv_oof, host_bootstrap, NUM_BASE, ACS, CAT
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

SEED = 5420
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'processed/aligned_2024/airbnb_acs_2024.csv'

CAT = ['room_type', 'property_type']
NUM_BASE = ['accommodates', 'bathrooms', 'bedrooms', 'beds', 'log_minimum_nights', 'latitude', 'longitude']
ACS = ['log_tract_income', 'tract_bachelors_or_higher_pct']


def load_split():
    """Return dict with full df, the 80% training hosts (train, y, groups, folds) and test indices.

    The test indices are returned only so the final run can score once; never use them while tuning.
    """
    df = pd.read_csv(DATA, dtype={'GEOID': str})
    # Row-wise transforms only (no information shared across rows -> no leakage).
    df['log_minimum_nights'] = np.log(df.minimum_nights)
    df['log_tract_income'] = np.log(df.tract_median_household_income)
    y_all = np.log(df.listed_price.to_numpy())
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, y_all, groups=df.host_group))
    train, y = df.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
    groups = train.host_group.to_numpy()
    assert set(groups).isdisjoint(set(df.host_group.iloc[te_idx]))
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(train, y, groups))
    return dict(df=df, y_all=y_all, train=train, y=y, groups=groups, folds=folds, tr_idx=tr_idx, te_idx=te_idx)


def preprocessor(num, scale=True):
    """Median imputation + missing indicators (+ scaling) for numbers, one-hot (rare < 30 merged) for categories.
    Fitted inside each training fold when wrapped in a Pipeline."""
    steps = [SimpleImputer(strategy='median', add_indicator=True)] + ([StandardScaler()] if scale else [])
    return ColumnTransformer([
        ('num', make_pipeline(*steps), num),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=30, sparse_output=False), CAT)])


def cv_oof(model, train, y, folds):
    """Out-of-fold predictions and per-fold RMSE for a fixed model setting."""
    pred = np.empty_like(y)
    fold_rmse = []
    for tr, va in folds:
        m = clone(model).fit(train.iloc[tr], y[tr])
        pred[va] = m.predict(train.iloc[va])
        fold_rmse.append(float(np.sqrt(np.mean((pred[va] - y[va]) ** 2))))
    return pred, fold_rmse


def host_bootstrap(oof, y, groups, B=2000, seed=SEED):
    """Paired host-cluster bootstrap of pooled out-of-fold RMSE.

    oof: {model_name: predictions}. Every model is scored on the SAME resampled hosts in each
    replicate, so differences between entries of the returned dict are paired.
    """
    rng = np.random.default_rng(seed)
    uh, inv = np.unique(groups, return_inverse=True)
    sq = {k: np.bincount(inv, weights=(v - y) ** 2, minlength=len(uh)) for k, v in oof.items()}
    cnt = np.bincount(inv, minlength=len(uh))
    boot = {k: np.empty(B) for k in oof}
    for b in range(B):
        w = np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh))
        n = (w * cnt).sum()
        for k in oof:
            boot[k][b] = np.sqrt((w * sq[k]).sum() / n)
    pooled = {k: float(np.sqrt(sq[k].sum() / cnt.sum())) for k in oof}
    return pooled, boot
