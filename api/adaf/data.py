"""Data loading, genre encoding, leakage-safe temporal splitting, and index helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from api.model import BASE_DIR, load_ratings

MOVIES_PATH = BASE_DIR / "dataset" / "movielens_100k.csv"
LIKE_THRESHOLD = 4  # positive feedback: rating >= 4 on the 1-5 MovieLens scale
SPLIT_SEED = 42  # only used to break exact timestamp ties deterministically


def load_movies() -> pd.DataFrame:
    """Movie metadata with title-cased titles and a whitespace-separated genre string.

    The CSV has 1,681 rows for 1,682 rating IDs; any rated movie missing from the
    CSV is added with an empty title/genre so downstream code never drops it.
    """
    movies = pd.read_csv(MOVIES_PATH)[["movie_id", "title", "year", "genres"]]
    movies["title"] = movies["title"].fillna("").astype(str).str.title()
    movies["genres"] = movies["genres"].fillna("").astype(str)
    rated = set(load_ratings()["movie_id"])
    missing = sorted(rated - set(movies["movie_id"]))
    if missing:
        filler = pd.DataFrame(
            {"movie_id": missing, "title": [f"Movie {m}" for m in missing], "year": np.nan, "genres": ""}
        )
        movies = pd.concat([movies, filler], ignore_index=True)
    return movies.sort_values("movie_id").reset_index(drop=True)


def genre_matrix(movies: pd.DataFrame, item_ids: np.ndarray, min_movies: int = 30) -> tuple[np.ndarray, list[str]]:
    """Binary item x genre matrix aligned to ``item_ids``.

    Genres attached to fewer than ``min_movies`` movies (e.g. News, Talk-Show) are
    dropped: with so little support they add noisy, near-empty dimensions to user
    profiles. Movies with no genre information get an all-zero row.
    """
    genre_of = movies.set_index("movie_id")["genres"].to_dict()
    counts: dict[str, int] = {}
    for value in movies["genres"]:
        for genre in value.split():
            counts[genre] = counts.get(genre, 0) + 1
    genres = sorted(g for g, c in counts.items() if c >= min_movies)
    col = {g: j for j, g in enumerate(genres)}
    mat = np.zeros((len(item_ids), len(genres)), dtype=np.float64)
    for row, item in enumerate(item_ids):
        for genre in genre_of.get(int(item), "").split():
            if genre in col:
                mat[row, col[genre]] = 1.0
    return mat, genres


def temporal_split(
    ratings: pd.DataFrame, val_frac: float = 0.10, test_frac: float = 0.20
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user chronological split into train / validation / test.

    Each user's ratings are ordered by timestamp (ties broken by movie_id); the
    latest ``test_frac`` go to test, the preceding ``val_frac`` to validation and
    the rest to training. Every user therefore keeps history in training (no user
    cold start at evaluation time) while each held-out interaction is strictly
    later than that user's training interactions. This mirrors deployment, where
    a recommender only knows the past.
    """
    ordered = ratings.sort_values(["user_id", "timestamp", "movie_id"]).copy()
    pos = ordered.groupby("user_id").cumcount()
    size = ordered.groupby("user_id")["movie_id"].transform("size")
    n_test = np.maximum(1, np.floor(size * test_frac)).astype(int)
    n_val = np.maximum(1, np.floor(size * val_frac)).astype(int)
    test_mask = pos >= size - n_test
    val_mask = (pos >= size - n_test - n_val) & ~test_mask
    train = ordered[~test_mask & ~val_mask].reset_index(drop=True)
    val = ordered[val_mask].reset_index(drop=True)
    test = ordered[test_mask].reset_index(drop=True)
    return train, val, test


def check_no_leakage(fit_ratings: pd.DataFrame, held_out: pd.DataFrame) -> dict:
    """Verify no (user, movie) pair or later-in-time interaction leaks into fitting data."""
    fit_pairs = set(zip(fit_ratings["user_id"], fit_ratings["movie_id"]))
    overlap = sum((u, m) in fit_pairs for u, m in zip(held_out["user_id"], held_out["movie_id"]))
    last_fit = fit_ratings.groupby("user_id")["timestamp"].max()
    first_held = held_out.groupby("user_id")["timestamp"].min()
    common = last_fit.index.intersection(first_held.index)
    temporal_violations = int((last_fit[common] > first_held[common]).sum())
    return {
        "pair_overlap": int(overlap),
        "users_with_fit_after_heldout": temporal_violations,
        "passed": overlap == 0 and temporal_violations == 0,
    }


@dataclass
class RatingIndex:
    """Dense user x item rating matrix with raw-ID <-> row/column maps."""

    user_ids: np.ndarray
    item_ids: np.ndarray
    R: np.ndarray  # ratings, 0 where missing
    M: np.ndarray  # boolean mask of observed ratings

    @classmethod
    def build(cls, ratings: pd.DataFrame, item_ids: np.ndarray | None = None) -> "RatingIndex":
        user_ids = np.sort(ratings["user_id"].unique())
        item_ids = np.sort(ratings["movie_id"].unique()) if item_ids is None else np.asarray(item_ids)
        u_pos = {u: i for i, u in enumerate(user_ids)}
        i_pos = {m: j for j, m in enumerate(item_ids)}
        keep = ratings["movie_id"].isin(i_pos)
        rows = ratings.loc[keep, "user_id"].map(u_pos).to_numpy()
        cols = ratings.loc[keep, "movie_id"].map(i_pos).to_numpy()
        R = np.zeros((len(user_ids), len(item_ids)))
        R[rows, cols] = ratings.loc[keep, "rating"].to_numpy(dtype=float)
        return cls(user_ids, item_ids, R, R > 0)

    def user_row(self, user_id: int) -> int | None:
        idx = np.searchsorted(self.user_ids, user_id)
        return int(idx) if idx < len(self.user_ids) and self.user_ids[idx] == user_id else None
