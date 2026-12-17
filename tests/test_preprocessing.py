import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from da_ml.preprocessing import TARGET, HousingPreprocessor, prepare_housing_dataset, split_features_target


@pytest.fixture
def fitted(housing):
    X, _ = split_features_target(housing)
    return HousingPreprocessor().fit(X), X


def test_all_numeric_no_missing(fitted):
    prep, X = fitted
    out = prep.transform(X)
    assert out.isna().sum().sum() == 0
    assert all(np.issubdtype(t, np.number) for t in out.dtypes)
    assert (out["total_bedrooms"] <= out["total_rooms"]).all()


def test_batch_without_rare_category_keeps_all_columns(fitted):
    # The mentor's case: ISLAND is rare, a batch without it used to lose a column
    prep, X = fitted
    batch = X[X["ocean_proximity"] != "ISLAND"].head(200)
    out = prep.transform(batch)
    assert list(out.columns) == prep.feature_names_out_
    assert "ocean_ISLAND" in out.columns and (out["ocean_ISLAND"] == 0).all()


def test_single_row_gives_same_columns_and_values(fitted):
    prep, X = fitted
    full = prep.transform(X)
    for i in [0, 7, 42]:
        one = prep.transform(X.iloc[[i]])
        assert list(one.columns) == list(full.columns)
        pd.testing.assert_frame_equal(one, full.iloc[[i]])


def test_row_order_does_not_change_the_result(fitted):
    prep, X = fitted
    shuffled = X.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(prep.transform(shuffled).sort_index(), prep.transform(X))


def test_column_order_of_input_does_not_matter(fitted):
    prep, X = fitted
    pd.testing.assert_frame_equal(prep.transform(X[X.columns[::-1]]), prep.transform(X))


def test_unknown_category_is_all_zeros(fitted):
    prep, X = fitted
    row = X.iloc[[0]].copy()
    row["ocean_proximity"] = "MOUNTAINS"
    out = prep.transform(row)
    assert out.filter(like="ocean_").sum(axis=1).item() == 0


def test_missing_bedrooms_use_share_learned_in_fit(fitted):
    prep, X = fitted
    row = X.iloc[[0]].copy()
    row["total_bedrooms"] = np.nan
    out = prep.transform(row)
    assert out["total_bedrooms"].item() == round(row["total_rooms"].item() * prep.bedroom_share_)


def test_transform_before_fit_raises(housing):
    X, _ = split_features_target(housing)
    with pytest.raises(NotFittedError):
        HousingPreprocessor().transform(X)


def test_fixed_categories_parameter(housing):
    X, _ = split_features_target(housing)
    no_island = X[X["ocean_proximity"] != "ISLAND"]
    learned = HousingPreprocessor().fit(no_island)
    assert "ocean_ISLAND" not in learned.feature_names_out_
    fixed = HousingPreprocessor(categories=["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]).fit(no_island)
    assert "ocean_ISLAND" in fixed.feature_names_out_


def test_prepare_dataset_keeps_target(housing):
    prepared = prepare_housing_dataset(housing, path=None)
    assert TARGET in prepared.columns
    assert len(prepared) == len(housing)
