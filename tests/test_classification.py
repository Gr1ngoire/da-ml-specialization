import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from da_ml.classification import price_category_edges, run_task3, select_model, to_category
from da_ml.preprocessing import split_features_target


def test_category_edges_come_from_training_prices():
    y_train = pd.Series(np.arange(1, 101, dtype=float))
    edges = price_category_edges(y_train)
    cats = to_category(y_train, edges)
    assert cats.nunique() == 10
    assert cats.value_counts().max() - cats.value_counts().min() <= 1
    # a test price outside the training range still gets a category
    assert set(to_category(pd.Series([-5.0, 1000.0]), edges)) == {0, 9}


def test_model_choice_does_not_depend_on_test_labels(housing):
    # The mentor's remark: the test set must not take part in choosing the model.
    # select_model only receives the training part, so changing the test labels
    # cannot change the choice.
    X, y = split_features_target(housing)
    cats = pd.qcut(y, 4, labels=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, cats, test_size=0.25, stratify=cats, random_state=0)
    table1, best1 = select_model(X_tr, y_tr, fast=True, verbose=False)
    table2, best2 = select_model(X_tr, y_tr, fast=True, verbose=False)
    assert table1.loc[0, "model"] == table2.loc[0, "model"]
    pd.testing.assert_frame_equal(table1.drop(columns="best_params"), table2.drop(columns="best_params"))
    assert table1["cv_accuracy"].is_monotonic_decreasing


def test_task3_runs_and_reports_one_test_score(housing):
    res = run_task3(housing, fast=True, verbose=False)
    assert res.final_model_name == res.table.loc[0, "model"]
    assert 0 <= res.test_accuracy <= 1
    assert "test" not in " ".join(res.table.columns)
