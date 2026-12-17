"""Task 3: classify blocks into 10 price categories (accuracy of at least 45%).

How the model is chosen (the test set is used exactly once):
1. Split 80/20 once. The test part is put aside.
2. Price categories: decile boundaries are computed on the training prices only
   and then applied to the test prices.
3. Every model family is tuned with GridSearchCV on the training part.
4. The tuned models are compared by their mean cross-validation accuracy on the
   same 5 training folds; the best one is the final model.
5. Only the final model is fitted on the whole training part and scored on the test part.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import HousingPreprocessor, impossible_rows, split_features_target

REQUIRED_ACCURACY = 0.45


def price_category_edges(y_train: pd.Series, q: int = 10) -> np.ndarray:
    """Decile boundaries of the training prices; the outer edges are open."""
    edges = np.unique(np.quantile(y_train, np.linspace(0, 1, q + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def to_category(y: pd.Series, edges: np.ndarray) -> pd.Series:
    return pd.Series(pd.cut(y, edges, labels=False, include_lowest=True), index=y.index).astype(int)


def _scaled(model) -> Pipeline:
    # kNN, SVM and gradient descent are sensitive to the scale of the features
    return Pipeline([("prep", HousingPreprocessor()), ("scale", StandardScaler()), ("model", model)])


def _unscaled(model) -> Pipeline:
    # trees split on thresholds, so they don't need scaling
    return Pipeline([("prep", HousingPreprocessor()), ("model", model)])


@dataclass
class Candidate:
    name: str
    pipeline: Pipeline
    grid: dict | list
    # tune on a stratified subsample of this size (for slow models); None = all training rows
    subsample: int | None = None


def candidates(fast: bool = False) -> list[Candidate]:
    """Model families and their hyperparameter grids. fast=True gives tiny grids for tests."""
    if fast:
        return [
            Candidate("kNN", _scaled(KNeighborsClassifier()), {"model__n_neighbors": [5, 15]}),
            Candidate("DecisionTree", _unscaled(DecisionTreeClassifier(random_state=42)),
                      {"model__max_depth": [3, None]}),
            Candidate("LogisticRegression", _scaled(LogisticRegression(max_iter=2000)), {"model__C": [1.0]}),
        ]
    return [
        Candidate("kNN", _scaled(KNeighborsClassifier()),
                  {"model__n_neighbors": [5, 15, 25, 40], "model__metric": ["euclidean", "manhattan"],
                   "model__weights": ["uniform", "distance"]}),
        Candidate("SGD (linear)", _scaled(SGDClassifier(max_iter=2000, tol=1e-4, early_stopping=True,
                                                        n_iter_no_change=10, random_state=42)),
                  {"model__loss": ["hinge", "log_loss", "modified_huber"], "model__alpha": [1e-5, 1e-4, 1e-3]}),
        Candidate("LogisticRegression", _scaled(LogisticRegression(max_iter=3000)), {"model__C": [0.1, 1, 10]}),
        Candidate("LinearSVC", _scaled(LinearSVC(max_iter=5000, random_state=42)), {"model__C": [0.1, 1]}),
        # SVC with rbf/poly kernels takes 25-45 s per fit on all rows, so the kernel and C
        # are chosen on a 5,000-row stratified subsample of the training part
        Candidate("SVM (kernel)", _scaled(SVC()),
                  [{"model__kernel": ["rbf"], "model__C": [1, 10, 30]},
                   {"model__kernel": ["poly"], "model__degree": [3], "model__C": [1, 10]},
                   {"model__kernel": ["sigmoid"], "model__C": [0.1, 1]}],
                  subsample=5000),
        Candidate("DecisionTree", _unscaled(DecisionTreeClassifier(random_state=42)),
                  {"model__max_depth": [5, 10, 15, None], "model__min_samples_leaf": [1, 20, 30]}),
        Candidate("RandomForest", _unscaled(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)),
                  {"model__min_samples_leaf": [1, 3]}),
        Candidate("HistGradientBoosting",
                  _unscaled(HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=42)),
                  {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [31, 63]}),
    ]


def select_model(X_train: pd.DataFrame, y_train: pd.Series, fast: bool = False,
                 n_splits: int = 5, random_state: int = 42, verbose: bool = True):
    """Tune every family and pick the best one by cross-validation on the training data only.

    Returns (table, best_pipeline). The table has one row per family with its best
    parameters and its mean CV accuracy on the same folds.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows, fitted = [], {}
    for c in candidates(fast):
        if c.subsample and len(X_train) > c.subsample:
            X_sub, _, y_sub, _ = train_test_split(X_train, y_train, train_size=c.subsample,
                                                  stratify=y_train, random_state=random_state)
            gs = GridSearchCV(c.pipeline, c.grid, cv=StratifiedKFold(3, shuffle=True, random_state=random_state),
                              scoring="accuracy", n_jobs=-1).fit(X_sub, y_sub)
            # the subsample score is not comparable with the others, so score the chosen
            # parameters again on the same folds of the full training part
            scores = cross_val_score(gs.best_estimator_, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
            mean, std = scores.mean(), scores.std()
        else:
            gs = GridSearchCV(c.pipeline, c.grid, cv=cv, scoring="accuracy", n_jobs=-1).fit(X_train, y_train)
            mean = gs.best_score_
            std = gs.cv_results_["std_test_score"][gs.best_index_]
        params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        rows.append({"model": c.name, "best_params": params, "cv_accuracy": mean, "cv_std": std})
        fitted[c.name] = gs.best_estimator_
        if verbose:
            print(f"{c.name}: CV accuracy {mean:.3f} ± {std:.3f} {params}")
    table = pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False).reset_index(drop=True)
    return table, fitted[table.loc[0, "model"]]


@dataclass
class Task3Result:
    table: pd.DataFrame
    final_model_name: str
    test_accuracy: float
    off_by_one: float
    edges: np.ndarray = field(repr=False)
    model: Pipeline = field(repr=False)


def run_task3(raw: pd.DataFrame, fast: bool = False, verbose: bool = True) -> Task3Result:
    raw = raw[~impossible_rows(raw)].reset_index(drop=True)
    X, y_price = split_features_target(raw)
    # stratify by price deciles so that every price range has the same share in both parts
    strata = pd.qcut(y_price, q=10, labels=False, duplicates="drop")
    X_tr, X_te, p_tr, p_te = train_test_split(X, y_price, test_size=0.2, stratify=strata, random_state=42)
    edges = price_category_edges(p_tr)
    y_tr, y_te = to_category(p_tr, edges), to_category(p_te, edges)

    table, best = select_model(X_tr, y_tr, fast=fast, verbose=verbose)
    name = table.loc[0, "model"]

    # The only time the test part is used: the final model, fitted on all training rows
    best.fit(X_tr, y_tr)
    pred = best.predict(X_te)
    acc = accuracy_score(y_te, pred)
    off = float((np.abs(pred - y_te.to_numpy()) <= 1).mean())
    if verbose:
        print(f"\nFinal model (chosen by CV): {name}. Test accuracy {acc:.3f} "
              f"(requirement >= {REQUIRED_ACCURACY}); off by at most one category: {off:.3f}")
    return Task3Result(table, name, float(acc), off, edges, best)
