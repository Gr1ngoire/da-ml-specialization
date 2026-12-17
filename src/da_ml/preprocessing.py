"""Task 1: turn the raw housing data into numerical features.

The preprocessing is a scikit-learn transformer with fit/transform:
- fit() learns everything that depends on data (the bedroom share used to fill
  missing values, the list of ocean_proximity categories, the output columns)
  from the training data only;
- transform() applies exactly the same rules to any batch, even a single row,
  and always returns the same columns in the same order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

TARGET = "median_house_value"
CATEGORICAL = "ocean_proximity"
NUMERIC_RAW = [
    "longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
    "population", "households", "median_income",
]
RATIO_COLS = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]


def _clean_name(name: str) -> str:
    return name.replace(" ", "_").replace("<", "lt")


class HousingPreprocessor(BaseEstimator, TransformerMixin):
    """Fill missing bedrooms, add ratio features and one-hot encode ocean_proximity.

    Parameters
    ----------
    categories : list of str or None
        ocean_proximity categories to encode. None means "learn them in fit()".
        A category that was not seen in fit() is encoded as all zeros.
    """

    def __init__(self, categories=None):
        self.categories = categories

    def fit(self, X: pd.DataFrame, y=None):
        X = self._check_input(X)
        # Bedrooms as a share of all rooms; the median ignores extreme blocks
        self.bedroom_share_ = float((X["total_bedrooms"] / X["total_rooms"]).median())
        if self.categories is None:
            self.categories_ = sorted(X[CATEGORICAL].dropna().unique().tolist())
        else:
            self.categories_ = list(self.categories)
        self.feature_names_out_ = list(self._transform(X).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_out_")
        X = self._check_input(X)
        out = self._transform(X)
        # Same columns, same order as in fit(), whatever the batch contains
        return out.reindex(columns=self.feature_names_out_, fill_value=0)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)

    @staticmethod
    def _check_input(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HousingPreprocessor expects a pandas DataFrame with the raw columns")
        missing = [c for c in NUMERIC_RAW + [CATEGORICAL] if c not in X.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return X

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[NUMERIC_RAW + [CATEGORICAL]].copy()
        # 1) Missing bedrooms: block size x the bedroom share learned in fit()
        df["total_bedrooms"] = df["total_bedrooms"].fillna((df["total_rooms"] * self.bedroom_share_).round())
        # 2) Ratios do not depend on the size of the block
        df["rooms_per_household"] = df["total_rooms"] / df["households"]
        df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
        df["population_per_household"] = df["population"] / df["households"]
        # 3) One-hot with a fixed list of categories. pd.Categorical makes get_dummies
        # create a column for every known category, even if this batch has no such rows;
        # an unknown category becomes NaN and therefore all zeros.
        known = df[CATEGORICAL].where(df[CATEGORICAL].isin(self.categories_))
        df[CATEGORICAL] = pd.Categorical(known, categories=self.categories_)
        df = pd.get_dummies(df, columns=[CATEGORICAL], prefix="ocean", dtype=int)
        df.columns = [_clean_name(c) for c in df.columns]
        return df


def split_features_target(raw: pd.DataFrame):
    """Raw feature columns and the target."""
    return raw.drop(columns=[TARGET]), raw[TARGET]


def censored_price(raw: pd.DataFrame) -> pd.Series:
    """500,001 means "500,000 or more": the real price is unknown."""
    return raw[TARGET] >= 500001


def impossible_rows(raw: pd.DataFrame) -> pd.Series:
    """Every household has at least one room and at least one person."""
    return (raw["total_rooms"] < raw["households"]) | (raw["households"] > raw["population"])


def prepare_housing_dataset(raw: pd.DataFrame, path: str | None = "housing_prepared.csv") -> pd.DataFrame:
    """Task 1 deliverable: the whole dataset as numbers, optionally saved to CSV.

    The models in tasks 2 and 3 do not use this table; they put HousingPreprocessor
    inside a Pipeline, so that it is fitted on the training part of every split.
    """
    X, y = split_features_target(raw)
    prepared = HousingPreprocessor().fit_transform(X)
    prepared[TARGET] = y.values
    assert prepared.isna().sum().sum() == 0
    assert all(np.issubdtype(t, np.number) for t in prepared.dtypes)
    if path:
        prepared.to_csv(path, index=False)
    return prepared
