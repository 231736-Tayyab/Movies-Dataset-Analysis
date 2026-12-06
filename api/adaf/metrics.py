"""Evaluation metrics. Definitions are in each docstring and in the README.

Notation: L_u is the top-K list for user u, Rel_u the user's held-out items rated
>= 4, C the set of items that were candidates for at least one user.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def ranking_metrics(lists: np.ndarray, relevant: list[set[int]], k: int) -> dict[str, float]:
    """Mean Precision@K = |L_u ∩ Rel_u|/K, Recall@K = |L_u ∩ Rel_u|/|Rel_u|,
    F1@K (per user, then averaged) and NDCG@K with binary gains
    (DCG = sum 1/log2(rank+1), normalised by the ideal DCG). Users with empty
    Rel_u are excluded by the caller."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    P, R, F, N = [], [], [], []
    for lst, rel in zip(lists, relevant):
        hits = np.array([int(i) in rel for i in lst[:k]], dtype=float)
        h = hits.sum()
        p, r = h / k, h / len(rel)
        P.append(p), R.append(r), F.append(0.0 if h == 0 else 2 * p * r / (p + r))
        N.append(float((hits * disc[: len(hits)]).sum() / disc[: min(len(rel), k)].sum()))
    return {f"precision@{k}": float(np.mean(P)), f"recall@{k}": float(np.mean(R)),
            f"f1@{k}": float(np.mean(F)), f"ndcg@{k}": float(np.mean(N))}


def ranking_auc(scores: np.ndarray, test_cols: list[np.ndarray], test_labels: list[np.ndarray]) -> float:
    """Mean per-user ROC-AUC of the ranking score at separating held-out liked (>=4)
    from not-liked items. Users whose held-out items are all one class are skipped.
    Applies to any scorer, including re-rankers that do not predict ratings."""
    aucs = []
    for row, (cols, labels) in enumerate(zip(test_cols, test_labels)):
        n_pos = labels.sum()
        n_neg = len(labels) - n_pos
        if 0 < n_pos < len(labels):
            # Mann-Whitney form of ROC-AUC (identical to sklearn's, ties count 1/2)
            ranks = rankdata(scores[row, cols])
            aucs.append((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else float("nan")


def gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative exposure vector (0 = equal, 1 = concentrated)."""
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def catalogue_metrics(lists: np.ndarray, G: np.ndarray, popularity: np.ndarray, tail: np.ndarray, candidate_items: np.ndarray) -> dict[str, float]:
    """
    * catalog_coverage   = |∪ L_u| / |C|
    * tail_coverage      = |∪ L_u ∩ Tail| / |C ∩ Tail|   (Tail = items outside the
                           20% most-rated items of the fitting data)
    * long_tail_share    = fraction of all recommendation slots filled by tail items
    * avg_rec_popularity = mean fitting-data rating count of recommended items (ARP)
    * intra_list_diversity = mean over lists of mean pairwise genre Jaccard distance
    * genre_diversity    = mean number of distinct genres per list
    * exposure_gini      = Gini of item recommendation counts over C
    """
    flat = lists[lists >= 0]
    rec_items = np.unique(flat)
    cand = np.where(candidate_items)[0]
    counts = np.bincount(flat, minlength=len(popularity))
    ild, gdiv = [], []
    Gb = G > 0
    for lst in lists:
        lst = lst[lst >= 0]
        if len(lst) < 2:
            continue
        g = Gb[lst]
        inter = g.astype(int) @ g.T.astype(int)
        size = g.sum(axis=1)
        union = size[:, None] + size[None, :] - inter
        dist = 1 - np.divide(inter, union, out=np.zeros(union.shape), where=union > 0)
        iu = np.triu_indices(len(lst), 1)
        ild.append(dist[iu].mean())
        gdiv.append(g.any(axis=0).sum())
    return {
        "catalog_coverage": float(len(rec_items) / max(len(cand), 1)),
        "tail_coverage": float(np.isin(rec_items, cand[tail[cand]]).sum() / max(tail[cand].sum(), 1)),
        "long_tail_share": float(tail[flat].mean()) if len(flat) else 0.0,
        "avg_rec_popularity": float(popularity[flat].mean()) if len(flat) else 0.0,
        "intra_list_diversity": float(np.mean(ild)) if ild else 0.0,
        "genre_diversity": float(np.mean(gdiv)) if gdiv else 0.0,
        "exposure_gini": gini(counts[cand]),
    }


def exposure_demand_metrics(lists: np.ndarray, seg_rows: np.ndarray, demand_lcb: np.ndarray, strong: np.ndarray, tail: np.ndarray, n_segments: int) -> dict[str, float]:
    """Simulated-exposure metrics (computed from generated lists, NOT real impressions).

    * demand_exposure_alignment: mean over segments of the Spearman correlation
      between items' segment demand (Bayesian LCB) and their exposure count in that
      segment's lists, over items that were recommended to or strongly demanded in it.
    * segment_exposure_disparity: max - min over segments of the share of slots
      filled with items that segment strongly demands (how unevenly segments are
      served with what they demonstrably like).
    * hdlp_exposure_share: share of slots given to high-demand low-popularity items
      (strong demand in the user's own segment AND tail item).
    * credible_underserved_recommended: distinct HDLP items recommended at least once.
    """
    corr, strong_share, hdlp_slots, total, hdlp_items = [], [], 0, 0, set()
    for s in range(n_segments):
        rows = np.where(seg_rows == s)[0]
        if len(rows) == 0:
            continue
        flat = lists[rows]
        flat = flat[flat >= 0]
        counts = np.bincount(flat, minlength=demand_lcb.shape[1]).astype(float)
        scope = (counts > 0) | strong[s]
        if scope.sum() > 2 and counts[scope].std() > 0:
            corr.append(spearmanr(demand_lcb[s][scope], counts[scope]).statistic)
        strong_share.append(strong[s][flat].mean() if len(flat) else 0.0)
        hd = strong[s] & tail
        hdlp_slots += int(hd[flat].sum())
        total += len(flat)
        hdlp_items.update(np.unique(flat[hd[flat]]).tolist())
    return {
        "demand_exposure_alignment": float(np.nanmean(corr)) if corr else float("nan"),
        "segment_exposure_disparity": float(max(strong_share) - min(strong_share)) if strong_share else 0.0,
        "strong_demand_slot_share": float(np.mean(strong_share)) if strong_share else 0.0,
        "hdlp_exposure_share": hdlp_slots / max(total, 1),
        "credible_underserved_recommended": len(hdlp_items),
    }
