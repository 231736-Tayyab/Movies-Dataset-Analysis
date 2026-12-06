"""Vectorized relevance scorers: the existing Surprise SVD and user-based cosine KNN.

Both reproduce the Surprise library's prediction rules exactly (verified in tests)
but score whole user x item matrices at once, which is what full-catalogue ranking
evaluation needs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader

from api.model import SVD_PARAMS
from api.adaf.data import RatingIndex


def fit_svd(ratings: pd.DataFrame) -> SVD:
    """Fit the project's existing SVD configuration on the given ratings only."""
    data = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], Reader(rating_scale=(1, 5)))
    model = SVD(**SVD_PARAMS)
    model.fit(data.build_full_trainset())
    return model


class SVDScorer:
    """Stores SVD factors as plain arrays so the artifact does not depend on Surprise internals."""

    def __init__(self, model: SVD):
        ts = model.trainset
        self.mu = float(ts.global_mean)
        self.user_ids = np.array([ts.to_raw_uid(i) for i in range(ts.n_users)])
        self.item_ids = np.array([ts.to_raw_iid(i) for i in range(ts.n_items)])
        self.bu, self.bi = np.asarray(model.bu), np.asarray(model.bi)
        self.pu, self.qi = np.asarray(model.pu), np.asarray(model.qi)
        self._u = {int(u): i for i, u in enumerate(self.user_ids)}
        self._i = {int(m): j for j, m in enumerate(self.item_ids)}

    def score(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Predicted ratings (users x items), clipped to [1, 5] exactly like Surprise.

        Unknown users/items fall back to the bias terms that are known, as Surprise does.
        """
        u_idx = np.array([self._u.get(int(u), -1) for u in user_ids])
        i_idx = np.array([self._i.get(int(m), -1) for m in item_ids])
        ku, ki = u_idx >= 0, i_idx >= 0
        bu = np.where(ku, self.bu[np.maximum(u_idx, 0)], 0.0)
        bi = np.where(ki, self.bi[np.maximum(i_idx, 0)], 0.0)
        pu = self.pu[np.maximum(u_idx, 0)] * ku[:, None]
        qi = self.qi[np.maximum(i_idx, 0)] * ki[:, None]
        est = self.mu + bu[:, None] + bi[None, :] + pu @ qi.T
        return np.clip(est, 1.0, 5.0)


class UserKNNScorer:
    """User-based cosine KNNBasic (k=40, min_k=1), matching Surprise's rule.

    sim(x, y) = sum_common r_x r_y / sqrt(sum_common r_x^2 * sum_common r_y^2)
    est(u, i) = sum_{v in topk raters of i, sim>0} sim(u,v) r_vi / sum sim(u,v);
    if no usable neighbour, the global mean is returned.
    """

    def __init__(self, index: RatingIndex, k: int = 40):
        self.index, self.k = index, k
        R, M = index.R, index.M.astype(float)
        num = R @ R.T
        sq = (R**2) @ M.T  # sq[x, y] = sum over items rated by y of r_x^2
        den = np.sqrt(sq * sq.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.sim = np.where(den > 0, num / den, 0.0)
        self.global_mean = float(R[index.M].mean())
        n_raters = index.M.sum(axis=0)
        # Items with <= k raters use every rater, so all users can be scored with one matmul.
        self._few = np.where(n_raters <= k)[0]
        self._many = np.where(n_raters > k)[0]
        pos_sim = np.clip(self.sim, 0, None)
        num_few = pos_sim @ R[:, self._few]
        den_few = pos_sim @ M[:, self._few]
        with np.errstate(divide="ignore", invalid="ignore"):
            self._est_few = np.where(den_few > 0, num_few / den_few, self.global_mean)
        self._R_many = R[:, self._many].astype(np.float32)
        self._M_many = index.M[:, self._many]

    def score_user(self, row: int) -> np.ndarray:
        s = self.sim[row]
        order = np.argsort(-s, kind="stable")
        s_o = s[order].astype(np.float32)
        M_o, R_o = self._M_many[order], self._R_many[order]
        include = M_o & (np.cumsum(M_o, axis=0, dtype=np.int16) <= self.k) & (s_o > 0)[:, None]
        weights = s_o[:, None] * include
        den = weights.sum(axis=0)
        est = np.empty(self.index.R.shape[1])
        est[self._few] = self._est_few[row]
        with np.errstate(divide="ignore", invalid="ignore"):
            est[self._many] = np.where(den > 0, (weights * R_o).sum(axis=0) / den, self.global_mean)
        return np.clip(est, 1.0, 5.0)

    def score_all(self) -> np.ndarray:
        return np.vstack([self.score_user(r) for r in range(len(self.index.user_ids))])

    def score(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        col = {int(m): j for j, m in enumerate(self.index.item_ids)}
        cols = np.array([col.get(int(m), -1) for m in item_ids])
        out = np.full((len(user_ids), len(item_ids)), self.global_mean)
        for r, u in enumerate(user_ids):
            row = self.index.user_row(int(u))
            if row is None:
                continue
            est = self.score_user(row)
            out[r, cols >= 0] = est[cols[cols >= 0]]
        return out
