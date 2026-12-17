"""Download and load the datasets used by the tasks."""
from __future__ import annotations

import glob
import io
import os
import zipfile
from dataclasses import dataclass

import pandas as pd

HOUSING_KAGGLE = "shibumohapatra/house-price"
SPAM_KAGGLE = "ozlerhakan/spam-or-not-spam-dataset"
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def _kaggle_csv(dataset: str) -> str:
    # kagglehub downloads public datasets without an API key and caches them
    import kagglehub

    path = kagglehub.dataset_download(dataset)
    files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No CSV file in {path}")
    return files[0]


def load_housing() -> pd.DataFrame:
    """Raw California housing data (20,640 rows, ocean_proximity as text)."""
    return pd.read_csv(_kaggle_csv(HOUSING_KAGGLE))


def load_spam() -> pd.DataFrame:
    """Raw spam dataset with columns email and label (1 = spam)."""
    return pd.read_csv(_kaggle_csv(SPAM_KAGGLE))


@dataclass
class MovieLens:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    users: pd.DataFrame
    genre_cols: list[str]


def download_movielens(data_dir: str = "data") -> str:
    """Download MovieLens 100k from GroupLens once; return the folder with u.data etc."""
    ml_dir = os.path.join(data_dir, "ml-100k")
    if not os.path.exists(os.path.join(ml_dir, "u.data")):
        import requests

        r = requests.get(MOVIELENS_URL, timeout=60)
        r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(data_dir)
    return ml_dir


def load_movielens(ml_dir: str | None = None) -> MovieLens:
    """Ratings, movies (with 19 genre flags) and users from MovieLens 100k."""
    ml_dir = ml_dir or download_movielens()
    ratings = pd.read_csv(os.path.join(ml_dir, "u.data"), sep="\t",
                          names=["user_id", "movie_id", "rating", "timestamp"])
    # u.item has no header row; the 19 genre names and their order come from u.genre
    genre_cols = (pd.read_csv(os.path.join(ml_dir, "u.genre"), sep="|", header=None,
                              names=["genre", "genre_id"])
                  .dropna().sort_values("genre_id")["genre"].tolist())
    movies = pd.read_csv(os.path.join(ml_dir, "u.item"), sep="|", encoding="latin-1",
                         names=["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + genre_cols)
    users = pd.read_csv(os.path.join(ml_dir, "u.user"), sep="|",
                        names=["user_id", "age", "gender", "occupation", "zip"])
    return MovieLens(ratings, movies, users, genre_cols)
