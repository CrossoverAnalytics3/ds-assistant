import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dsa import load_library  # noqa: E402


@pytest.fixture(scope="session")
def lib():
    return load_library()


@pytest.fixture(scope="session")
def R(lib):
    """R('recipe_id') returns the recipe's entry function."""
    cache = {}

    def get(rid):
        if rid not in cache:
            cache[rid] = lib.load(rid)
        return cache[rid]

    return get


@pytest.fixture(scope="session")
def clf_df():
    """Bookings-like data with a known signal: long lead time and no requests raise cancellation."""
    rng = np.random.default_rng(0)
    n = 1500
    lead = rng.gamma(2, 40, n)
    price = rng.normal(100, 25, n)
    requests = rng.poisson(1, n)
    segment = rng.choice(["online", "offline", "corporate"], n, p=[0.6, 0.3, 0.1])
    noise = rng.normal(0, 1, n)
    logit = -2.0 + 0.015 * lead - 0.6 * requests + 0.8 * (segment == "online")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({"booking_id": np.arange(n), "lead_time": lead, "price": price,
                       "requests": requests, "segment": segment, "noise": noise, "canceled": y})
    df.loc[rng.choice(n, 40, replace=False), "price"] = np.nan
    return df


@pytest.fixture(scope="session")
def clf_split(clf_df):
    from sklearn.model_selection import train_test_split
    X = pd.get_dummies(clf_df.drop(columns=["booking_id", "canceled"]), columns=["segment"],
                       drop_first=True, dtype=float)
    X["price"] = X["price"].fillna(X["price"].median())
    y = clf_df["canceled"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
    return Xtr, Xte, ytr, yte


@pytest.fixture(scope="session")
def reg_data():
    rng = np.random.default_rng(1)
    n = 600
    X = pd.DataFrame({"screen": rng.normal(15, 3, n), "ram": rng.choice([4.0, 8.0, 16.0], n),
                      "age_days": rng.uniform(100, 1000, n)})
    y = 50 + 6 * X["screen"] + 4 * X["ram"] - 0.05 * X["age_days"] + rng.normal(0, 5, n)
    return X.iloc[:450], y.iloc[:450], X.iloc[450:], y.iloc[450:]


@pytest.fixture(scope="session")
def monthly_series():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2018-01-01", periods=72, freq="MS")
    t = np.arange(72)
    y = 200 + 2 * t + 30 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 5, 72)
    return pd.Series(y, index=idx)


@pytest.fixture(scope="session")
def blobs():
    from sklearn.datasets import make_blobs
    from sklearn.preprocessing import StandardScaler
    X, labels = make_blobs(n_samples=400, centers=3, n_features=4, cluster_std=0.8, random_state=3)
    return pd.DataFrame(StandardScaler().fit_transform(X), columns=list("abcd")), labels


class FakeLLM:
    """Returns canned replies in order, and records the prompts it saw."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


@pytest.fixture
def fake_llm():
    return FakeLLM
