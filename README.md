# DataArt ML Engineer learning path: practical tasks

The six practical tasks of the course, moved from a Colab notebook into an installable Python package with tests.

| Task | Module | What it does |
|---|---|---|
| 1 | `da_ml.preprocessing` | Housing data to numbers: `HousingPreprocessor` (fit/transform) |
| 2 | `da_ml.regression` | Linear regression, anomalies, 5-fold cross-validation |
| 3 | `da_ml.classification` | 10 price categories, model chosen by cross-validation (accuracy ≥ 45%) |
| 4 | `da_ml.spam` | TF-IDF spam classifier (accuracy ≥ 70%, both classes) |
| 5 | `da_ml.recommender` | MovieLens 100k recommendations with cosine similarity |
| 6 | this README | TensorFlow Playground links |

## Install and run

With [uv](https://docs.astral.sh/uv/), using the exact versions pinned in `uv.lock`:

```bash
uv sync --extra dev               # creates .venv and installs the locked versions
uv run pytest                     # unit tests on small synthetic data, no downloads
uv run python -m da_ml task1      # or task2 ... task5, or all
uv run python -m da_ml task3 --fast  # quick check of task 3 with tiny grids
```

With plain pip (versions are resolved from the ranges in `pyproject.toml`):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m da_ml task1
```

The housing and spam datasets come from Kaggle through `kagglehub` (public, no API key). MovieLens 100k is downloaded from GroupLens into `data/` on first use.

In Google Colab:

```python
!pip install -q "git+https://github.com/Gr1ngoire/da-ml-specialization.git@<branch>"
!python -m da_ml all
```

## Changes after the review

**1. Task 3 no longer chooses the model on the test set.** Before, SVM parameters, tree depth and the best of 19 variants were picked by test accuracy, so the reported score was optimistic. Now:
1. the data is split 80/20 once and the test part is put aside;
2. the price category boundaries (deciles) are computed on the training prices only;
3. every model family is tuned with `GridSearchCV` on the training part;
4. the tuned families are compared by mean cross-validation accuracy on the same 5 training folds, and the best one becomes the final model;
5. only that final model is scored on the test part, once.

The rbf/poly SVM is slow on all rows, so its kernel and `C` are chosen on a 5,000-row stratified subsample of the training part, and the chosen setting is then scored on the same 5 folds as the others.

**2. Preprocessing is safe on new data.** `preprocess_housing()` became `HousingPreprocessor`, a scikit-learn transformer. `fit()` learns the bedroom share for missing values, the `ocean_proximity` categories and the output columns from the training data. `transform()` always returns the same 16 columns in the same order: a batch without `ISLAND` still gets an `ocean_ISLAND` column of zeros, a single row works, and an unknown category becomes all zeros. The models put the preprocessor inside a `Pipeline`, so it is fitted on the training part of every split. The tests in `tests/test_preprocessing.py` cover these cases.

## Results

| Task | Result | Requirement |
|---|---|---|
| 2 | Linear regression without anomalies + log features: R² 0.645 (5-fold CV, rows with a real price); gradient boosting: R² 0.812 | — |
| 3 | HistGradientBoosting chosen by CV: 49.0% ± 0.4 CV accuracy on the training part, **49.6% on the test part** (used once); off by at most one category in 83.7% | ≥ 45% |
| 4 | TF-IDF + LogisticRegression / LinearSVC: 99.3% accuracy, 81 of 85 spam caught, no normal email marked as spam | ≥ 70%, both classes |
| 5 | For user 17 (favourite: Swingers, 1996): movie 42, Clerks (1994); most similar user: 657 | — |

Task 3 cross-validation on the training part (5 folds, the same folds for every family):

| Family | Best parameters | CV accuracy |
|---|---|---|
| HistGradientBoosting | learning_rate=0.05, max_leaf_nodes=31 | **49.0% ± 0.4** |
| RandomForest | 300 trees, min_samples_leaf=3 | 47.9% ± 0.9 |
| SVM | rbf, C=30 | 42.7% ± 0.7 |
| DecisionTree | max_depth=15, min_samples_leaf=20 | 40.5% ± 0.6 |
| kNN | K=25, manhattan, weights=distance | 38.7% ± 0.8 |
| LogisticRegression | C=10 | 36.1% ± 0.4 |
| SGD | log_loss, alpha=0.001 | 32.3% ± 0.9 |
| LinearSVC | C=1 | 31.9% ± 0.4 |

The task 2 numbers come from the notebook run; the package now fits the preprocessing inside every fold, so a new run may differ in the third decimal.

## Task 6. TensorFlow Playground

The principle: the closer the input features are to the shape of the class boundary, the simpler the network can be.

| Dataset | Features | Layers | Test loss |
|---|---|---|---|
| [Gauss](https://playground.tensorflow.org/#activation=tanh&batchSize=10&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&seed=0.50000&showTestData=false&discretize=false&percTrainData=50&cosX=false&cosY=false&collectStats=false&problem=classification&initZero=false&hideText=false&dataset=gauss&networkShape=1&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&sinX=false&sinY=false) | X1, X2 | 1 neuron | 0.000 |
| [Circle](https://playground.tensorflow.org/#activation=tanh&batchSize=10&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&seed=0.50000&showTestData=false&discretize=false&percTrainData=50&cosX=false&cosY=false&collectStats=false&problem=classification&initZero=false&hideText=false&dataset=circle&networkShape=2&x=false&y=false&xTimesY=false&xSquared=true&ySquared=true&sinX=false&sinY=false) | X1², X2² | 2 neurons | 0.001 |
| [XOR](https://playground.tensorflow.org/#activation=tanh&batchSize=10&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&seed=0.50000&showTestData=false&discretize=false&percTrainData=50&cosX=false&cosY=false&collectStats=false&problem=classification&initZero=false&hideText=false&dataset=xor&networkShape=2&x=false&y=false&xTimesY=true&xSquared=false&ySquared=false&sinX=false&sinY=false) | X1·X2 | 2 neurons | 0.000 |
| [Spiral](https://playground.tensorflow.org/#activation=tanh&batchSize=10&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&seed=0.50000&showTestData=false&discretize=false&percTrainData=50&cosX=false&cosY=false&collectStats=false&problem=classification&initZero=false&hideText=false&dataset=spiral&networkShape=8,8,5&x=true&y=true&xTimesY=true&xSquared=true&ySquared=true&sinX=true&sinY=true) | X1, X2, X1², X2², X1·X2, sin(X1), sin(X2) | 8, 8, 5 (tanh) | 0.014 after about 300 epochs |

Shared settings: learning rate 0.03, batch size 10, noise 0, train/test 50/50, no regularization.

## Project layout

```
pyproject.toml          package metadata and dependencies
uv.lock                 exact versions of all dependencies (uv lock)
src/da_ml/
  data.py               dataset download and loading
  preprocessing.py      task 1
  regression.py         task 2
  classification.py     task 3
  spam.py               task 4
  recommender.py        task 5
  __main__.py           command line: python -m da_ml ...
tests/                  pytest, synthetic data only
.github/workflows/      runs the tests on every push and pull request
```
