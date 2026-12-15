import pandas as pd

from da_ml.data import MovieLens
from da_ml.recommender import rating_matrix, run_task5, similar_movies, similar_users


def make_ml():
    ratings = pd.DataFrame([
        (1, 10, 5), (1, 11, 3),
        (2, 10, 5), (2, 12, 5), (2, 11, 3),
        (3, 13, 4), (3, 14, 5),
        (4, 10, 4), (4, 12, 4),
    ], columns=["user_id", "movie_id", "rating"])
    movies = pd.DataFrame({"movie_id": [10, 11, 12, 13, 14], "title": list("ABCDE"),
                           "Comedy": [1, 1, 1, 0, 0], "Drama": [0, 1, 0, 1, 1]})
    users = pd.DataFrame({"user_id": [1, 2, 3, 4]})
    return MovieLens(ratings, movies, users, ["Comedy", "Drama"])


def test_similar_movies_exclude_seen_and_itself():
    R = rating_matrix(make_ml().ratings)
    sims = similar_movies(R, 10, exclude={11})
    assert 10 not in sims.index and 11 not in sims.index
    assert sims.index[0] == 12  # watched by the same people as movie 10


def test_similar_users_exclude_self():
    R = rating_matrix(make_ml().ratings)
    sims = similar_users(R, 1)
    assert 1 not in sims.index
    assert sims.index[0] == 2


def test_task5_answer():
    res = run_task5(make_ml(), user_id=1, verbose=False)
    assert res.favourite_movie == 10
    assert res.recommended_movie == 12
    assert res.similar_user == 2
