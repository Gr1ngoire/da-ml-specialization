import pandas as pd

from da_ml.spam import clean_emails, run_task4


def make_spam(n_ham=60, n_spam=20):
    ham = [f"hi team the meeting {i} is moved please review the agenda" for i in range(n_ham)]
    spam = [f"win a free prize {i} click here now claim your money" for i in range(n_spam)]
    df = pd.DataFrame({"email": ham + spam + [ham[0], None], "label": [0] * n_ham + [1] * n_spam + [0, 0]})
    return df


def test_clean_removes_empty_and_repeated():
    cleaned = clean_emails(make_spam())
    assert cleaned["email"].is_unique
    assert cleaned["email"].notna().all()
    assert len(cleaned) == 80


def test_models_predict_both_classes():
    table, models = run_task4(make_spam(), min_df=1, verbose=False)
    assert (table["accuracy"] >= 0.7).all()
    preds = models["TF-IDF + LogisticRegression"].predict(["please review the meeting agenda",
                                                          "click here to claim your free prize money"])
    assert list(preds) == [0, 1]
