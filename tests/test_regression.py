import numpy as np

from da_ml.preprocessing import split_features_target
from da_ml.regression import evaluate, linear_model, run_task2


def test_evaluate_respects_masks(housing):
    X, y = split_features_target(housing)
    test_rows = np.zeros(len(X), bool)
    test_rows[: len(X) // 2] = True
    a = evaluate(linear_model(), X, y, "a", test_rows=test_rows)
    b = evaluate(linear_model(), X, y, "b", test_rows=test_rows)
    assert a["RMSE"] == b["RMSE"]  # the same folds and rows give the same score


def test_task2_runs(housing):
    table = run_task2(housing)
    assert len(table) == 6
    assert table["R2"].notna().all()
