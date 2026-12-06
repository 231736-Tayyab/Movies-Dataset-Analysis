"""The five ADAF-Rec stages.

1. User preference modelling  -> ``build_user_profiles``
2. Audience segmentation      -> ``segment_users`` / ``describe_segments``
3. Audience demand estimation -> ``estimate_demand``
4. Exposure-gap detection     -> ``compute_exposure`` / ``compute_gaps``
5. Confidence-aware re-ranking-> ``rerank_components`` / ``combine``

All functions operate on one consistent population: the ratings passed to
``ADAFModel.fit`` (training data during experiments, never test data).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from api.adaf.data import LIKE_THRESHOLD

FALLBACK_SEGMENT = -1  # "all users" segment for users with too little history


# --------------------------------------------------------------------------- Stage 1
def build_user_profiles(
    R: np.ndarray, M: np.ndarray, G: np.ndarray, shrinkage: float = 5.0
) -> dict[str, np.ndarray]:
    """Genre preference representation for each row of the rating matrix.

    * ``share[u, g]``: fraction of u's rating activity on genre g. A movie with
      several genres splits one unit of activity evenly among them, so shares sum
      to 1 for users who rated any genre-tagged movie.
    * ``affinity[u, g]``: shrunken mean of u's mean-centred ratings in genre g,
      ``sum(r - mean_u) / (n_ug + shrinkage)``. The ``shrinkage`` term acts as a
      zero-mean prior worth ``shrinkage`` pseudo-ratings, so a genre seen once
      cannot produce an extreme affinity (sparse-history handling).
    * ``mean``, ``std``, ``n``: rating tendency and activity (descriptive).
    """
    Mf = M.astype(float)
    n = Mf.sum(axis=1)
    safe_n = np.maximum(n, 1)
    mean = np.where(n > 0, R.sum(axis=1) / safe_n, 0.0)
    var = np.where(n > 0, ((R - mean[:, None]) ** 2 * Mf).sum(axis=1) / safe_n, 0.0)
    g_rows = G.sum(axis=1, keepdims=True)
    G_norm = np.divide(G, g_rows, out=np.zeros_like(G), where=g_rows > 0)
    act = Mf @ G_norm
    tot = act.sum(axis=1, keepdims=True)
    share = np.divide(act, tot, out=np.zeros_like(act), where=tot > 0)
    dev = (R - mean[:, None]) * Mf
    n_g = Mf @ G
    affinity = (dev @ G) / (n_g + shrinkage)
    return {"share": share, "affinity": affinity, "mean": mean, "std": np.sqrt(var), "n": n, "n_genre": n_g}


def profile_features(profile: dict[str, np.ndarray]) -> np.ndarray:
    """Clustering features: genre shares (what users watch) + affinities (how they rate it)."""
    return np.hstack([profile["share"], profile["affinity"]])


# --------------------------------------------------------------------------- Stage 2
@dataclass
class Segmentation:
    scaler: StandardScaler
    kmeans: KMeans
    k: int
    selection: list[dict]  # validation scores for each candidate k
    min_history: int

    def assign(self, features: np.ndarray, n_ratings: np.ndarray) -> np.ndarray:
        """Assign segments; users below ``min_history`` go to the fallback segment."""
        labels = self.kmeans.predict(self.scaler.transform(features))
        return np.where(n_ratings >= self.min_history, labels, FALLBACK_SEGMENT)


def segment_users(
    features: np.ndarray,
    n_ratings: np.ndarray,
    k_range: range = range(3, 9),
    min_history: int = 5,
    min_size_frac: float = 0.03,
    seed: int = 42,
) -> Segmentation:
    """K-Means on standardized preference features; k chosen by silhouette score.

    k=2 is excluded because two clusters on taste data mostly separate heavy from
    light raters rather than taste groups; very small clusters (< ``min_size_frac``
    of users) are rejected because their demand estimates would be too sparse.
    Only users with at least ``min_history`` ratings are used to fit the clustering.
    """
    eligible = n_ratings >= min_history
    if eligible.sum() < max(k_range.start, 2) + 1:
        raise ValueError("Not enough users with sufficient history to build audience segments.")
    scaler = StandardScaler().fit(features[eligible])
    X = scaler.transform(features[eligible])
    candidates = []
    for k in k_range:
        if k >= len(X):
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sizes = np.bincount(km.labels_, minlength=k)
        sil = float(silhouette_score(X, km.labels_, random_state=seed))
        candidates.append(
            {"k": k, "silhouette": sil, "inertia": float(km.inertia_), "min_size": int(sizes.min()),
             "valid": bool(sizes.min() >= min_size_frac * len(X)), "_model": km}
        )
    valid = [c for c in candidates if c["valid"]] or candidates
    best = max(valid, key=lambda c: c["silhouette"])
    selection = [{k: v for k, v in c.items() if k != "_model"} for c in candidates]
    return Segmentation(scaler, best["_model"], best["k"], selection, min_history)


def describe_segments(
    segments: np.ndarray, profile: dict[str, np.ndarray], genres: list[str]
) -> list[dict]:
    """Data-driven segment descriptions.

    A genre characterises a segment when its activity share is clearly above the
    population share (lift = segment share / population share) *and* the segment
    rates it above its own average (positive mean affinity). Labels are derived
    from those genres only; if no genre has lift >= 1.15 the segment is "mixed".
    """
    pop_share = profile["share"].mean(axis=0)
    out = []
    for s in sorted(set(segments.tolist())):
        idx = segments == s
        share = profile["share"][idx].mean(axis=0)
        aff = profile["affinity"][idx].mean(axis=0)
        lift = np.divide(share, pop_share, out=np.ones_like(share), where=pop_share > 0)
        order = np.argsort(-lift)
        top = [j for j in order if lift[j] >= 1.15 and aff[j] > -0.05][:3]
        if s == FALLBACK_SEGMENT:
            label = "Sparse-history users (global fallback)"
        elif top:
            label = "-".join(genres[j] for j in top[:2]) + "-oriented audience"
        else:
            label = "Mixed-genre audience"
        under = [genres[j] for j in np.argsort(lift)[:2] if lift[j] < 0.85]
        parts = [f"{genres[j]} ({lift[j]:.2f}x usual share, affinity {aff[j]:+.2f})" for j in top]
        description = (
            ("Over-represents " + ", ".join(parts) + ". " if parts else "No genre strongly over-represented. ")
            + (f"Under-represents {', '.join(under)}. " if under else "")
            + f"Mean rating {profile['mean'][idx].mean():.2f}, median {int(np.median(profile['n'][idx]))} ratings per user."
        )
        out.append({
            "segment": int(s), "label": label, "description": description, "size": int(idx.sum()),
            "share_of_users": float(idx.mean()), "mean_rating": float(profile["mean"][idx].mean()),
            "median_ratings_per_user": float(np.median(profile["n"][idx])),
            "top_genres": [genres[j] for j in top],
            "genre_profile": {g: {"share": float(share[j]), "lift": float(lift[j]), "affinity": float(aff[j])}
                              for j, g in enumerate(genres)},
        })
    return out


# --------------------------------------------------------------------------- Stage 3
def _empirical_beta_prior(k: np.ndarray, n: np.ndarray, n_min: int) -> tuple[float, float]:
    """Method-of-moments Beta prior (mean mu, strength kappa) for one segment.

    mu is the segment's pooled positive rate. The between-movie variance tau^2 is
    the observed variance of per-movie rates minus the expected binomial sampling
    variance; kappa = mu(1-mu)/tau^2 - 1. kappa is the number of pseudo-ratings a
    movie needs before its own evidence outweighs the segment prior.
    """
    mu = float(k.sum() / n.sum()) if n.sum() > 0 else 0.5
    use = n >= n_min
    if use.sum() < 10:
        return mu, 10.0
    p = k[use] / n[use]
    sampling = mu * (1 - mu) * np.mean(1.0 / n[use])
    tau2 = max(float(p.var()) - sampling, 1e-4)
    kappa = float(np.clip(mu * (1 - mu) / tau2 - 1, 2.0, 200.0))
    return mu, kappa


def wilson_lower_bound(k: np.ndarray, n: np.ndarray, z: float = 1.645) -> np.ndarray:
    """One-sided 95% Wilson score lower bound for k/n (0 where n == 0). Reported for comparison."""
    n_safe = np.maximum(n, 1)
    p = k / n_safe
    centre = p + z * z / (2 * n_safe)
    margin = z * np.sqrt(p * (1 - p) / n_safe + z * z / (4 * n_safe**2))
    return np.where(n > 0, (centre - margin) / (1 + z * z / n_safe), 0.0)


def estimate_demand(
    ratings: pd.DataFrame,
    user_segment: dict[int, int],
    item_ids: np.ndarray,
    segment_ids: list[int],
    n_min: int = 5,
    credible: float = 0.05,
) -> pd.DataFrame:
    """Movie x segment demand table (every pair, including pairs with no ratings).

    Demand(m, s) is the probability that a user in segment s rates movie m
    positively (>= 4). It is estimated with a Beta-Binomial model whose prior is
    fitted per segment (empirical Bayes):

        posterior   = Beta(k + kappa*mu, n - k + kappa*(1-mu))
        demand      = posterior mean (Bayesian-smoothed rate)
        demand_lcb  = 5th percentile of the posterior (confidence-adjusted demand)
        confidence  = n / (n + kappa)   (weight of the movie's own evidence)

    A movie with no ratings in a segment gets the *prior*, not zero demand, and is
    labelled ``insufficient``. Categories:

        insufficient  n < n_min
        strong        demand_lcb > mu  (>= 95% posterior probability the movie beats
                                        the segment's typical positive rate)
        potential     posterior mean > mu but not yet credible
        weak          posterior mean <= mu
    """
    df = ratings.assign(segment=ratings["user_id"].map(user_segment), pos=(ratings["rating"] >= LIKE_THRESHOLD))
    grouped = df.groupby(["segment", "movie_id"]).agg(n=("rating", "size"), k=("pos", "sum"), avg=("rating", "mean"))
    frames = []
    for s in segment_ids:
        if s == FALLBACK_SEGMENT:  # global audience: every user
            g = df.groupby("movie_id").agg(n=("rating", "size"), k=("pos", "sum"), avg=("rating", "mean"))
        elif s in grouped.index.get_level_values(0):
            g = grouped.xs(s, level="segment")
        else:  # segment with no ratings at all: every movie is "insufficient"
            g = pd.DataFrame(columns=["n", "k", "avg"], dtype=float)
        g = g.reindex(item_ids)
        n = g["n"].fillna(0).to_numpy(float)
        k = g["k"].fillna(0).to_numpy(float)
        mu, kappa = _empirical_beta_prior(k, n, n_min)
        a, b = k + kappa * mu, n - k + kappa * (1 - mu)
        lcb = beta_dist.ppf(credible, a, b)
        post = a / (a + b)
        category = np.where(n < n_min, "insufficient", np.where(lcb > mu, "strong", np.where(post > mu, "potential", "weak")))
        frames.append(pd.DataFrame({
            "segment": s, "movie_id": item_ids, "n": n.astype(int), "k": k.astype(int),
            "avg_rating": g["avg"].to_numpy(), "raw_rate": np.where(n > 0, k / np.maximum(n, 1), np.nan),
            "demand": post, "demand_lcb": lcb, "wilson_lcb": wilson_lower_bound(k, n),
            "confidence": n / (n + kappa), "segment_base_rate": mu, "prior_strength": kappa, "category": category,
        }))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- Stage 4
def top_k(scores: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k candidate columns per row (-1 padding if fewer candidates)."""
    masked = np.where(candidates, scores, -np.inf)
    k_eff = min(k, scores.shape[1])
    part = np.argpartition(-masked, k_eff - 1, axis=1)[:, :k_eff]
    order = np.argsort(-np.take_along_axis(masked, part, axis=1), axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1)
    valid = np.take_along_axis(masked, idx, axis=1) > -np.inf
    return np.where(valid, idx, -1)


def compute_exposure(
    lists: np.ndarray, candidates: np.ndarray, segments: np.ndarray, segment_ids: list[int]
) -> dict[str, np.ndarray]:
    """Simulated exposure of each item within each segment.

    exposure_rate(m, s) = (# users in s whose baseline top-K contains m)
                          / (# users in s for whom m was an eligible candidate)

    Dividing by *eligible* users controls for segment size and for availability
    (a movie a user already rated cannot be recommended to them). This is
    exposure in *simulated* top-K lists, not real platform impressions.
    """
    n_users, n_items = candidates.shape
    rec = np.zeros((n_users, n_items))
    rows = np.repeat(np.arange(n_users), lists.shape[1])
    cols = lists.ravel()
    ok = cols >= 0
    rec[rows[ok], cols[ok]] = 1.0
    S = np.stack([(segments == s) if s != FALLBACK_SEGMENT else np.ones(n_users, bool) for s in segment_ids]).astype(float)
    rec_count = S @ rec
    eligible = S @ candidates.astype(float)
    rate = np.divide(rec_count, eligible, out=np.full_like(rec_count, np.nan), where=eligible > 0)
    return {"rec_count": rec_count, "eligible": eligible, "rate": rate}


def _pct_rank(values: np.ndarray) -> np.ndarray:
    """Mid-rank percentile in (0, 1); ties share the average rank."""
    if len(values) == 0:
        return values
    return (rankdata(values, method="average") - 0.5) / len(values)


def compute_gaps(
    demand: pd.DataFrame, exposure: dict[str, np.ndarray], item_ids: np.ndarray, segment_ids: list[int],
    n_min: int = 5, gap_threshold: float = 0.5, demand_col: str = "demand_lcb", require_evidence: bool = True,
) -> pd.DataFrame:
    """Exposure gap per (movie, segment).

    Why percentiles: demand is P(positive rating) (~0.5 scale) while exposure is
    P(appearing in a top-K list) (~K/|candidates|, i.e. ~0.01 scale); subtracting
    raw values is meaningless. Instead, within each segment and over the same
    *assessable* item set (eligible for >= 1 user and, when ``require_evidence``,
    with >= n_min segment ratings) both are converted to mid-rank percentiles:

        gap(m, s) = pct_demand(m, s) - pct_exposure(m, s)   in [-1, 1]

    A positive gap means the movie ranks higher on credible segment demand than on
    baseline recommendation exposure. Movies outside the assessable set get no gap
    (status ``insufficient_evidence`` or ``unavailable``) rather than a fake one.

    ``is_opportunity`` = strong demand AND gap >= gap_threshold AND exposure at or
    below the segment's median assessable exposure.
    """
    frames = []
    for si, s in enumerate(segment_ids):
        d = demand[demand["segment"] == s].set_index("movie_id").reindex(item_ids)
        rate = exposure["rate"][si]
        elig = exposure["eligible"][si]
        n = d["n"].to_numpy()
        available = elig > 0
        assess = available & ((n >= n_min) if require_evidence else (n >= 1))
        dem_val = d[demand_col].fillna(0).to_numpy()
        gap = np.full(len(item_ids), np.nan)
        pd_, pe_ = np.full(len(item_ids), np.nan), np.full(len(item_ids), np.nan)
        if assess.any():
            pd_[assess] = _pct_rank(dem_val[assess])
            pe_[assess] = _pct_rank(rate[assess])
            gap[assess] = pd_[assess] - pe_[assess]
        median_rate = np.nanmedian(rate[assess]) if assess.any() else np.nan
        status = np.where(~available, "unavailable", np.where(~assess, "insufficient_evidence", "assessed"))
        opp = assess & (d["category"].to_numpy() == "strong") & (gap >= gap_threshold) & (rate <= median_rate)
        frames.append(pd.DataFrame({
            "segment": s, "movie_id": item_ids, "demand": d["demand"].to_numpy(), "demand_lcb": d["demand_lcb"].to_numpy(),
            "confidence": d["confidence"].to_numpy(), "category": d["category"].to_numpy(), "n": n,
            "exposure_rate": rate, "rec_count": exposure["rec_count"][si], "eligible_users": elig,
            "demand_pct": pd_, "exposure_pct": pe_, "gap": gap, "status": status, "is_opportunity": opp,
        }))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- Stage 5
@dataclass(frozen=True)
class Variant:
    """A re-ranking configuration. ``demand``/``gap`` modes: 'none', 'raw' or 'confident'."""

    name: str
    demand: str = "none"
    gap: str = "none"
    w_demand: float = 0.0
    w_gap: float = 0.0

    @property
    def w_rel(self) -> float:
        return 1.0 - self.w_demand - self.w_gap


def segment_component_tables(
    demand: pd.DataFrame, gaps_conf: pd.DataFrame, gaps_raw: pd.DataFrame, item_ids: np.ndarray, segment_ids: list[int]
) -> dict[str, np.ndarray]:
    """Per-(segment, item) component matrices in [0, 1] used by the re-ranker.

    * demand_conf: percentile (within segment, whole catalogue) of the Bayesian
      lower credible bound -> high only with strong *and* well-supported demand.
    * demand_raw : percentile of the naive k/n rate (unrated -> 0). Ablation only.
    * gap_conf   : max(gap, 0) * confidence, and only for movies whose demand is
      ``strong``; low-evidence movies can never be promoted through the gap.
    * gap_raw    : max(gap computed from raw rates over any-evidence items, 0). Ablation only.
    """
    shape = (len(segment_ids), len(item_ids))
    out = {k: np.zeros(shape) for k in ("demand_conf", "demand_raw", "gap_conf", "gap_raw")}
    for si, s in enumerate(segment_ids):
        d = demand[demand["segment"] == s].set_index("movie_id").reindex(item_ids)
        out["demand_conf"][si] = _pct_rank(d["demand_lcb"].fillna(0).to_numpy())
        out["demand_raw"][si] = _pct_rank(d["raw_rate"].fillna(0).to_numpy())
        gc = gaps_conf[gaps_conf["segment"] == s].set_index("movie_id").reindex(item_ids)
        strong = (gc["category"] == "strong").to_numpy()
        out["gap_conf"][si] = np.where(strong, np.clip(gc["gap"].fillna(0).to_numpy(), 0, None) * gc["confidence"].fillna(0).to_numpy(), 0)
        gr = gaps_raw[gaps_raw["segment"] == s].set_index("movie_id").reindex(item_ids)
        out["gap_raw"][si] = np.clip(gr["gap"].fillna(0).to_numpy(), 0, None)
    return out


def normalize_relevance(scores: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Per-user min-max scaling of predicted ratings over that user's candidate set."""
    masked = np.where(candidates, scores, np.nan)
    lo = np.nanmin(np.where(candidates.any(axis=1, keepdims=True), masked, 0), axis=1, keepdims=True)
    hi = np.nanmax(np.where(candidates.any(axis=1, keepdims=True), masked, 1), axis=1, keepdims=True)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return np.where(candidates, (scores - lo) / span, 0.0)


def combine(rel: np.ndarray, seg_rows: np.ndarray, tables: dict[str, np.ndarray], variant: Variant) -> dict[str, np.ndarray]:
    """Final score = w_rel*relevance + w_demand*DemandComponent + w_gap*GapComponent.

    All components lie in [0, 1] so the weights are directly interpretable as the
    share of the score each signal controls; w_rel >= 0.5 is enforced by the tuning
    grid so personal relevance always dominates.
    """
    D = np.zeros_like(rel) if variant.demand == "none" else tables[f"demand_{'conf' if variant.demand == 'confident' else 'raw'}"][seg_rows]
    Gp = np.zeros_like(rel) if variant.gap == "none" else tables[f"gap_{'conf' if variant.gap == 'confident' else 'raw'}"][seg_rows]
    return {"score": variant.w_rel * rel + variant.w_demand * D + variant.w_gap * Gp, "demand": D, "gap": Gp}
