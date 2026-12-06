"""ADAF-Rec: the connected five-stage pipeline, persistence, inference and reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from api.model import BASE_DIR
from api.adaf.data import RatingIndex, genre_matrix
from api.adaf.scoring import SVDScorer, UserKNNScorer, fit_svd
from api.adaf.stages import (
    FALLBACK_SEGMENT, Variant, build_user_profiles, combine, compute_exposure, compute_gaps,
    describe_segments, estimate_demand, normalize_relevance, profile_features, segment_component_tables,
    segment_users, top_k,
)

ARTIFACT_PATH = BASE_DIR / "models" / "adaf_rec.joblib"
REPORT_DIR = BASE_DIR / "reports" / "adaf"
ARTIFACT_VERSION = 1


@dataclass
class ADAFConfig:
    """All tunable settings. Weights default to the validation-selected values written
    by ``python -m api.adaf.experiments`` (see reports/adaf/selected_config.json)."""

    k: int = 10                     # recommendation list length (baseline exposure and output)
    shrinkage: float = 5.0          # genre-affinity pseudo-ratings (Stage 1)
    min_history: int = 5            # users with fewer ratings use the global segment
    k_range: tuple[int, int] = (3, 9)
    n_min: int = 5                  # minimum segment ratings to assess demand / gaps
    gap_threshold: float = 0.5      # percentile gap needed to flag an opportunity
    tail_fraction: float = 0.8      # items outside the 20% most-rated are "tail"
    w_demand: float = 0.1
    w_gap: float = 0.1
    seed: int = 42

    def variant(self) -> Variant:
        return Variant("ADAF-Rec", "confident", "confident", self.w_demand, self.w_gap)


VARIANT_LABELS = {
    "svd": "SVD baseline",
    "svd_raw_demand": "SVD + audience demand (raw)",
    "svd_raw_gap": "SVD + exposure gap (raw)",
    "svd_conf_demand": "SVD + confidence-aware demand",
    "svd_conf_gap": "SVD + confidence-aware exposure gap",
    "adaf_no_confidence": "SVD + demand + exposure gap (= ADAF-Rec without confidence)",
    "adaf": "ADAF-Rec (complete)",
}
VARIANT_MODES = {
    "svd": ("none", "none"), "svd_raw_demand": ("raw", "none"), "svd_raw_gap": ("none", "raw"),
    "svd_conf_demand": ("confident", "none"), "svd_conf_gap": ("none", "confident"),
    "adaf_no_confidence": ("raw", "raw"), "adaf": ("confident", "confident"),
}


@dataclass
class ADAFModel:
    config: ADAFConfig = field(default_factory=ADAFConfig)

    # ------------------------------------------------------------------ training
    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame, svd_model=None) -> "ADAFModel":
        """Run Stages 1-4 on ``ratings`` (the only data the model ever sees)."""
        cfg = self.config
        self.ratings = ratings[["user_id", "movie_id", "rating", "timestamp"]].reset_index(drop=True)
        self.item_ids = np.sort(self.ratings["movie_id"].unique())
        index = RatingIndex.build(self.ratings, self.item_ids)
        self.user_ids = index.user_ids
        self.G, self.genres = genre_matrix(movies, self.item_ids)
        meta = movies.set_index("movie_id").reindex(self.item_ids)
        self.titles = meta["title"].fillna("").to_numpy()
        self.years = meta["year"].to_numpy()
        self.genre_str = meta["genres"].fillna("").to_numpy()
        self.svd = SVDScorer(svd_model if svd_model is not None else fit_svd(self.ratings))

        # Stage 1 - preference modelling
        self.profile = build_user_profiles(index.R, index.M, self.G, cfg.shrinkage)
        feats = profile_features(self.profile)
        # Stage 2 - segmentation
        self.segmentation = segment_users(feats, self.profile["n"], range(*cfg.k_range), cfg.min_history, seed=cfg.seed)
        self.user_segments = self.segmentation.assign(feats, self.profile["n"])
        self.segment_ids = list(range(self.segmentation.k)) + [FALLBACK_SEGMENT]
        self.segment_info = describe_segments(self.user_segments, self.profile, self.genres)
        # Stage 3 - demand
        seg_map = dict(zip(self.user_ids.tolist(), self.user_segments.tolist()))
        self.demand = estimate_demand(self.ratings, seg_map, self.item_ids, self.segment_ids, cfg.n_min)
        # Stage 4 - baseline lists, exposure, gaps
        rel = self.svd.score(self.user_ids, self.item_ids)
        cand = ~index.M
        self.baseline_lists = top_k(rel, cand, cfg.k)
        self.exposure = compute_exposure(self.baseline_lists, cand, self.user_segments, self.segment_ids)
        self.gaps = compute_gaps(self.demand, self.exposure, self.item_ids, self.segment_ids, cfg.n_min, cfg.gap_threshold)
        self.gaps_raw = compute_gaps(self.demand, self.exposure, self.item_ids, self.segment_ids, cfg.n_min,
                                     cfg.gap_threshold, demand_col="raw_rate", require_evidence=False)
        # Stage 5 inputs
        self.tables = segment_component_tables(self.demand, self.gaps, self.gaps_raw, self.item_ids, self.segment_ids)
        self.popularity = index.M.sum(axis=0).astype(float)
        head_n = int(np.ceil(len(self.item_ids) * (1 - cfg.tail_fraction)))
        head = np.argsort(-self.popularity, kind="stable")[:head_n]
        self.tail = np.ones(len(self.item_ids), bool)
        self.tail[head] = False
        return self

    # ------------------------------------------------------------------ caches
    @cached_property
    def index(self) -> RatingIndex:
        return RatingIndex.build(self.ratings, self.item_ids)

    @cached_property
    def relevance(self) -> np.ndarray:
        return self.svd.score(self.user_ids, self.item_ids)

    @cached_property
    def knn(self) -> UserKNNScorer:
        return UserKNNScorer(self.index)

    def seg_rows(self, segments: np.ndarray) -> np.ndarray:
        pos = {s: i for i, s in enumerate(self.segment_ids)}
        return np.array([pos[int(s)] for s in segments])

    # ------------------------------------------------------------------ Stage 5
    def score_matrix(self, variant: Variant, relevance: np.ndarray | None = None, candidates: np.ndarray | None = None) -> np.ndarray:
        rel = self.relevance if relevance is None else relevance
        cand = ~self.index.M if candidates is None else candidates
        rel_n = normalize_relevance(rel, cand)
        return combine(rel_n, self.seg_rows(self.user_segments), self.tables, variant)["score"]

    def variant(self, key: str, w_demand: float | None = None, w_gap: float | None = None) -> Variant:
        d, g = VARIANT_MODES[key]
        wd = (self.config.w_demand if w_demand is None else w_demand) if d != "none" else 0.0
        wg = (self.config.w_gap if w_gap is None else w_gap) if g != "none" else 0.0
        return Variant(VARIANT_LABELS[key], d, g, wd, wg)

    def recommend(self, user_id: int, k: int | None = None, method: str = "adaf", variant: Variant | None = None,
                  genres: list[str] | None = None) -> dict:
        """Top-k unseen movies for a known user with every ADAF-Rec component and an explanation.

        ``method``: 'adaf' (default), 'svd' or 'knn'. Already-rated movies are always excluded.
        """
        row = self.index.user_row(int(user_id))
        if row is None:
            raise KeyError(f"Unknown user_id: {user_id}.")
        k = k or self.config.k
        cand = ~self.index.M[row]
        if genres:
            cand &= np.array([any(g in s.split() for g in genres) for s in self.genre_str])
        seg = int(self.user_segments[row])
        si = self.segment_ids.index(seg)
        rel = self.relevance[row]
        rel_n = normalize_relevance(rel[None, :], cand[None, :])[0]
        v = variant or self.config.variant()
        comp = combine(rel_n[None, :], np.array([si]), self.tables, v)
        adaf_score = comp["score"][0]
        if method == "svd":
            score = rel
        elif method == "knn":
            score = self.knn.score_user(row)
        else:
            score = adaf_score
        order = np.where(cand, score, -np.inf)
        idx = np.argsort(-order, kind="stable")[: min(k, int(cand.sum()))]
        svd_rank = np.empty(len(rel), int)
        svd_order = np.argsort(-np.where(cand, rel, -np.inf), kind="stable")
        svd_rank[svd_order] = np.arange(1, len(rel) + 1)
        gaps = self.gaps[self.gaps["segment"] == seg].set_index("movie_id")
        dem = self.demand[self.demand["segment"] == seg].set_index("movie_id")
        info = next(s for s in self.segment_info if s["segment"] == seg)
        items = []
        for rank, j in enumerate(idx, start=1):
            mid = int(self.item_ids[j])
            d, g = dem.loc[mid], gaps.loc[mid]
            parts = {"relevance": v.w_rel * rel_n[j], "demand": v.w_demand * comp["demand"][0, j], "gap": v.w_gap * comp["gap"][0, j]}
            entry = {
                "rank": rank, "movie_id": mid, "title": str(self.titles[j]),
                "year": int(self.years[j]) if pd.notna(self.years[j]) else None, "genres": str(self.genre_str[j]),
                "predicted_rating": round(float(rel[j]), 4), "svd_rank": int(svd_rank[j]),
                "knn_score": None, "demand": round(float(d["demand"]), 4), "demand_lcb": round(float(d["demand_lcb"]), 4),
                "demand_confidence": round(float(d["confidence"]), 4), "demand_category": str(d["category"]),
                "segment_ratings": int(d["n"]), "segment_positive": int(d["k"]),
                "simulated_exposure": None if pd.isna(g["exposure_rate"]) else round(float(g["exposure_rate"]), 4),
                "exposure_gap": None if pd.isna(g["gap"]) else round(float(g["gap"]), 4),
                "is_opportunity": bool(g["is_opportunity"]), "adaf_score": round(float(adaf_score[j]), 4),
                "score_breakdown": {key: round(float(val), 4) for key, val in parts.items()},
                "rating_count": int(self.popularity[j]), "is_long_tail": bool(self.tail[j]),
            }
            if method == "knn":
                entry["knn_score"] = round(float(score[j]), 4)
            entry["explanation"] = self.explain(entry, d, info, parts)
            items.append(entry)
        return {
            "user_id": int(user_id), "method": method, "segment": seg, "segment_label": info["label"],
            "user_ratings": int(self.profile["n"][row]), "sparse_history": bool(self.profile["n"][row] < self.config.min_history),
            "weights": {"relevance": v.w_rel, "demand": v.w_demand, "exposure_gap": v.w_gap},
            "recommendations": items,
        }

    def explain(self, e: dict, d: pd.Series, info: dict, parts: dict) -> str:
        """Explanation built only from the computed components of this recommendation."""
        seg_name = info["label"]
        base = float(d["segment_base_rate"])
        lines = []
        if e["segment_ratings"] > 0:
            evidence = (
                f"In your audience segment ({seg_name}), {e['segment_positive']} of {e['segment_ratings']} raters "
                f"gave it 4+ stars ({e['segment_positive'] / e['segment_ratings']:.0%}; segment average {base:.0%})."
            )
        else:
            evidence = f"No one in your audience segment ({seg_name}) has rated it yet, so no demand boost is applied."
        cat = e["demand_category"]
        moved = e["svd_rank"] - e["rank"]
        if e["is_opportunity"] and parts["gap"] > 0:
            lines.append(
                f"Promoted because users in your segment show strong positive preference for it while it has low simulated "
                f"recommendation exposure (it appears in {e['simulated_exposure']:.1%} of this segment's baseline top-{self.config.k} "
                f"lists; demand-minus-exposure percentile gap {e['exposure_gap']:+.2f})."
            )
        elif parts["gap"] > 0:
            lines.append(f"Received an exposure-gap boost: segment demand ranks above its simulated exposure (gap {e['exposure_gap']:+.2f}).")
        elif parts["demand"] > parts["relevance"] * 0.5:
            lines.append("Supported mainly by credible demand within your audience segment.")
        else:
            lines.append(f"Ranked mainly on personal relevance: SVD predicts {e['predicted_rating']:.2f}/5 for you.")
        lines.append(evidence)
        conf_text = {
            "strong": f"The demand estimate is backed by sufficient evidence (95% lower bound {e['demand_lcb']:.0%} exceeds the segment average).",
            "potential": "Segment demand is above average but not yet statistically credible, so it gets no exposure-gap promotion.",
            "weak": "Segment demand is not above average, so no audience boost was given.",
            "insufficient": "There is too little segment evidence to judge demand; it was not promoted on audience grounds.",
        }[cat]
        lines.append(conf_text)
        if moved > 0:
            lines.append(f"ADAF-Rec moved it from SVD rank {e['svd_rank']} to {e['rank']}.")
        return " ".join(lines)

    # ------------------------------------------------------------------ reports
    def _movie_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        info = pd.DataFrame({"movie_id": self.item_ids, "title": self.titles, "genres": self.genre_str,
                             "rating_count": self.popularity.astype(int), "is_long_tail": self.tail})
        labels = {s["segment"]: s["label"] for s in self.segment_info}
        return df.merge(info, on="movie_id", how="left").assign(segment_label=lambda x: x["segment"].map(labels))

    def demand_report(self, segment: int | None = None, category: str | None = None, limit: int = 50) -> pd.DataFrame:
        df = self.demand[self.demand["segment"] != FALLBACK_SEGMENT] if segment is None else self.demand[self.demand["segment"] == segment]
        if category:
            df = df[df["category"] == category]
        return self._movie_frame(df.sort_values("demand_lcb", ascending=False).head(limit))

    def gap_report(self, segment: int | None = None, only_opportunities: bool = False, limit: int = 50) -> pd.DataFrame:
        df = self.gaps[(self.gaps["segment"] != FALLBACK_SEGMENT) & (self.gaps["status"] == "assessed")]
        if segment is not None:
            df = df[df["segment"] == segment]
        if only_opportunities:
            df = df[df["is_opportunity"]]
        return self._movie_frame(df.sort_values(["gap", "demand_lcb"], ascending=False).head(limit))

    def opportunity_analysis(self, limit: int = 50) -> dict:
        """Catalogue opportunities from demand, exposure and confidence (never popularity alone).

        opportunity_score = max(gap, 0) * confidence * demand_lift, where
        demand_lift = (demand_lcb - base_rate) / (1 - base_rate) is the credible
        excess of positive feedback over the segment's typical rate.
        """
        g = self.gaps[(self.gaps["segment"] != FALLBACK_SEGMENT)].copy()
        g["demand_lift"] = (g["demand_lcb"] - self.demand.loc[g.index, "segment_base_rate"].to_numpy()) / (
            1 - self.demand.loc[g.index, "segment_base_rate"].to_numpy())
        g["opportunity_score"] = np.clip(g["gap"].fillna(0), 0, None) * g["confidence"] * np.clip(g["demand_lift"], 0, None)
        opp = self._movie_frame(g[g["is_opportunity"]].sort_values("opportunity_score", ascending=False))
        opp["reason"] = [
            f"{r.segment_label}: {r.demand_lcb:.0%} credible positive rate (n={int(r.n)}, confidence {r.confidence:.2f}) "
            f"vs exposure in {r.exposure_rate:.1%} of eligible users' baseline lists (gap {r.gap:+.2f})."
            for r in opp.itertuples()
        ]
        # movie-level quadrants
        seg_d = self.demand[self.demand["segment"] != FALLBACK_SEGMENT]
        strong_any = seg_d.groupby("movie_id")["category"].apply(lambda c: (c == "strong").any()).reindex(self.item_ids).to_numpy()
        assessable = seg_d.groupby("movie_id")["category"].apply(lambda c: (c != "insufficient").any()).reindex(self.item_ids).to_numpy()
        quadrant = np.where(~assessable, "insufficient evidence",
                            np.where(self.tail, np.where(strong_any, "low popularity / high demand", "low popularity / low demand"),
                                     np.where(strong_any, "high popularity / high demand", "high popularity / low demand")))
        quad_counts = pd.Series(quadrant).value_counts().to_dict()
        # underserved segments
        segs = []
        for s in self.segment_info:
            if s["segment"] == FALLBACK_SEGMENT or s["size"] == 0:
                continue
            sg = g[g["segment"] == s["segment"]]
            strong = sg[sg["category"] == "strong"]
            rows = np.where(self.user_segments == s["segment"])[0]
            flat = self.baseline_lists[rows].ravel()
            flat = flat[flat >= 0]
            strong_mask = (self.demand[self.demand["segment"] == s["segment"]]["category"] == "strong").to_numpy()
            segs.append({
                "segment": s["segment"], "label": s["label"], "size": s["size"],
                "strong_demand_movies": int(len(strong)), "opportunities": int(sg["is_opportunity"].sum()),
                "mean_gap_strong": float(strong["gap"].mean()) if len(strong) else None,
                "baseline_slots_on_strong_demand": float(strong_mask[flat].mean()) if len(flat) else 0.0,
            })
        segs.sort(key=lambda x: x["baseline_slots_on_strong_demand"])
        # underserved genres: share of credible demand vs share of baseline slots
        strong_pairs = g[g["category"] == "strong"]
        col = {m: j for j, m in enumerate(self.item_ids)}
        dem_share = self.G[[col[m] for m in strong_pairs["movie_id"]]].sum(axis=0)
        dem_share = dem_share / max(dem_share.sum(), 1)
        flat_all = self.baseline_lists[self.baseline_lists >= 0]
        slot_share = self.G[flat_all].sum(axis=0)
        slot_share = slot_share / max(slot_share.sum(), 1)
        genres = sorted(
            [{"genre": gname, "credible_demand_share": float(dem_share[j]), "baseline_slot_share": float(slot_share[j]),
              "representation_ratio": float(slot_share[j] / dem_share[j]) if dem_share[j] > 0 else None}
             for j, gname in enumerate(self.genres)],
            key=lambda x: (x["representation_ratio"] is None, x["representation_ratio"] or 0))
        return {
            "opportunities": opp.head(limit), "n_opportunities": int(len(opp)),
            "n_unique_opportunity_movies": int(opp["movie_id"].nunique()),
            "movie_quadrants": quad_counts, "underserved_segments": segs, "genre_representation": genres,
        }

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path = ARTIFACT_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items() if k not in ("index", "relevance", "knn")}
        state["config"] = asdict(self.config)
        joblib.dump({"version": ARTIFACT_VERSION, "state": state}, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path = ARTIFACT_PATH) -> "ADAFModel":
        if not Path(path).is_file():
            raise FileNotFoundError(f"ADAF-Rec artifact not found at {path}. Run `python -m api.train_adaf` first.")
        payload = joblib.load(path)
        if payload.get("version") != ARTIFACT_VERSION:
            raise ValueError("Incompatible ADAF-Rec artifact version; retrain with `python -m api.train_adaf`.")
        state = dict(payload["state"])
        cfg = state.pop("config")
        cfg["k_range"] = tuple(cfg["k_range"])
        model = cls(ADAFConfig(**cfg))
        model.__dict__.update(state)
        return model
