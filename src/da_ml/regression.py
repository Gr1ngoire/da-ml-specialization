"""Task 2: linear regression, anomalies and cross-validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import RATIO_COLS, HousingPreprocessor, censored_price, impossible_rows, split_features_target

SKEWED = ["total_rooms", "total_bedrooms", "population", "households"] + RATIO_COLS


class Log1pColumns(BaseEstimator, TransformerMixin):
    """log(1 + x) for the given columns: compresses long right tails."""

    def __init__(self, columns=tuple(SKEWED)):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        cols = list(self.columns)
        X[cols] = np.log1p(X[cols])
        return X


def linear_model(log_features: bool = False):
    steps = [HousingPreprocessor()]
    if log_features:
        steps.append(Log1pColumns())
    return make_pipeline(*steps, StandardScaler(), LinearRegression())


def boosting_model():
    return make_pipeline(HousingPreprocessor(), HistGradientBoostingRegressor(random_state=42))


def evaluate(model, X, y, name, train_rows=None, test_rows=None, n_splits=5, random_state=42) -> dict:
    """K-fold cross-validation with two masks.

    train_rows: which rows the model may learn from;
    test_rows: which rows it is scored on.
    The folds depend only on random_state, so all variants are scored on the same rows.
    """
    n = len(X)
    train_rows = np.ones(n, bool) if train_rows is None else np.asarray(train_rows, bool)
    test_rows = np.ones(n, bool) if test_rows is None else np.asarray(test_rows, bool)
    rmse, mae, r2 = [], [], []
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X):
        tr, te = tr[train_rows[tr]], te[test_rows[te]]
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])  # a fresh, unfitted copy for every fold
        p = m.predict(X.iloc[te])
        rmse.append(mean_squared_error(y.iloc[te], p) ** 0.5)
        mae.append(mean_absolute_error(y.iloc[te], p))
        r2.append(r2_score(y.iloc[te], p))
    return {"model": name, "RMSE": float(np.mean(rmse)), "RMSE_std": float(np.std(rmse)),
            "MAE": float(np.mean(mae)), "R2": float(np.mean(r2))}


def run_task2(raw: pd.DataFrame) -> pd.DataFrame:
    """All variants on the same folds, scored on the same rows with a real (not censored) price."""
    raw = raw.reset_index(drop=True)
    X, y = split_features_target(raw)
    real_price = ~censored_price(raw)
    anomaly = censored_price(raw) | impossible_rows(raw)
    rows = [
        evaluate(linear_model(), X, y, "LinearRegression, all data, scored on all rows"),
        evaluate(linear_model(), X, y, "LinearRegression, trained on all rows", test_rows=real_price),
        evaluate(linear_model(), X, y, "LinearRegression, without anomalies", train_rows=~anomaly, test_rows=real_price),
        evaluate(linear_model(log_features=True), X, y, "LinearRegression, without anomalies + log features",
                 train_rows=~anomaly, test_rows=real_price),
        evaluate(boosting_model(), X, y, "GradientBoosting, trained on all rows", test_rows=real_price),
        evaluate(boosting_model(), X, y, "GradientBoosting, without anomalies", train_rows=~anomaly, test_rows=real_price),
    ]
    return pd.DataFrame(rows)
