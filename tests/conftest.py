import numpy as np
import pandas as pd
import pytest

CATEGORIES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


def make_housing(n=400, seed=0, island_rows=5):
    """Synthetic raw housing data with the same columns as the Kaggle file.

    The price depends on income and location, so models can learn something.
    ISLAND is rare on purpose, as in the real data (5 rows).
    """
    rng = np.random.default_rng(seed)
    cats = rng.choice([c for c in CATEGORIES if c != "ISLAND"], size=n)
    cats[:island_rows] = "ISLAND"
    households = rng.integers(50, 1500, n)
    rooms = (households * rng.uniform(3, 7, n)).round()
    income = rng.uniform(0.5, 15, n)
    df = pd.DataFrame({
        "longitude": rng.uniform(-124, -114, n),
        "latitude": rng.uniform(32, 42, n),
        "housing_median_age": rng.integers(1, 53, n).astype(float),
        "total_rooms": rooms,
        "total_bedrooms": (rooms * rng.uniform(0.15, 0.25, n)).round(),
        "population": (households * rng.uniform(1.5, 4, n)).round(),
        "households": households.astype(float),
        "median_income": income,
        "ocean_proximity": cats,
    })
    bonus = pd.Series(cats).map({"INLAND": -60000, "ISLAND": 150000}).fillna(30000).to_numpy()
    price = 40000 * income + bonus + rng.normal(0, 20000, n)
    df["median_house_value"] = np.clip(price, 15000, 500001).round()
    df.loc[rng.choice(n, 10, replace=False), "total_bedrooms"] = np.nan
    return df


@pytest.fixture
def housing():
    return make_housing()
