"""Task 5: movie recommendations on MovieLens 100k with cosine similarity."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import MovieLens


def rating_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """User x movie matrix, 0 = not rated."""
    return ratings.pivot_table(index="user_id", columns="movie_id", values="rating").fillna(0)


def similar_movies(R: pd.DataFrame, movie_id: int, exclude=(), top: int = 5) -> pd.Series:
    """Item-based CF: cosine similarity between columns (movies)."""
    sim = pd.Series(cosine_similarity(R.T.loc[[movie_id]], R.T).ravel(), index=R.columns)
    return sim.drop(index=[movie_id, *exclude], errors="ignore").sort_values(ascending=False).head(top)


def similar_users(R: pd.DataFrame, user_id: int, top: int = 5) -> pd.Series:
    """User-based CF: cosine similarity between rows (users)."""
    sim = pd.Series(cosine_similarity(R.loc[[user_id]], R).ravel(), index=R.index)
    return sim.drop(index=user_id).sort_values(ascending=False).head(top)


def genre_similarity(movies: pd.DataFrame, genre_cols: list[str], movie_id: int) -> pd.Series:
    """Content-based: TF-IDF on genre words + cosine similarity."""
    docs = movies[genre_cols].apply(
        lambda r: " ".join(g.replace("'", "").replace("-", "") for g in genre_cols if r[g] == 1), axis=1)
    tfidf = TfidfVectorizer().fit_transform(docs)
    row = movies.index[movies.movie_id == movie_id][0]
    return pd.Series(cosine_similarity(tfidf[row], tfidf).ravel(), index=movies.movie_id)


@dataclass
class Task5Result:
    favourite_movie: int
    recommended_movie: int
    recommended_title: str
    similar_user: int
    same_genre_count: int


def run_task5(ml: MovieLens, user_id: int = 17, verbose: bool = True) -> Task5Result:
    mine = ml.ratings[ml.ratings.user_id == user_id].sort_values("rating", ascending=False, kind="stable")
    fav = int(mine.iloc[0]["movie_id"])
    seen = set(mine["movie_id"])
    R = rating_matrix(ml.ratings)
    items = similar_movies(R, fav, exclude=seen)
    users = similar_users(R, user_id)
    same_genre = int((genre_similarity(ml.movies, ml.genre_cols, fav).drop(index=list(seen)) > 0.999).sum())
    rec = int(items.index[0])
    title = ml.movies.loc[ml.movies.movie_id == rec, "title"].item()
    result = Task5Result(fav, rec, title, int(users.index[0]), same_genre)
    if verbose:
        print(result)
    return result
