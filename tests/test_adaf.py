"""Unit and integration tests for ADAF-Rec (all five stages, metrics, API, persistence)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from surprise import Dataset, KNNBasic, Reader

from api import app as api_module
from api.adaf.data import RatingIndex, check_no_leakage, load_movies, temporal_split
from api.adaf.metrics import catalogue_metrics, gini, ranking_auc, ranking_metrics
from api.adaf.pipeline import ADAFConfig, ADAFModel
from api.adaf.scoring import SVDScorer, UserKNNScorer, fit_svd
from api.adaf.stages import (
    FALLBACK_SEGMENT, Variant, build_user_profiles, combine, compute_exposure, compute_gaps, estimate_demand,
    normalize_relevance, segment_users, top_k, wilson_lower_bound,
)
from api.model import load_ratings


# ----------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def ratings():
    return load_ratings()


@pytest.fixture(scope="session")
def movies():
    return load_movies()


@pytest.fixture(scope="session")
def split(ratings):
    return temporal_split(ratings)


@pytest.fixture(scope="session")
def model(split, movies):
    """Complete pipeline fitted on the temporal TRAIN split only."""
    train, _, _ = split
    return ADAFModel(ADAFConfig(w_demand=0.1, w_gap=0.15)).fit(train, movies)


# ----------------------------------------------------------------- data / leakage
def test_temporal_split_is_leakage_free_and_complete(ratings, split):
    train, val, test = split
    assert len(train) + len(val) + len(test) == len(ratings)
    assert check_no_leakage(train, val)["passed"]
    assert check_no_leakage(pd.concat([train, val]), test)["passed"]
    assert set(test["user_id"]) <= set(train["user_id"])


def test_model_never_sees_test_ratings(model, split):
    _, _, test = split
    pairs = model.ratings.merge(test[["user_id", "movie_id"]], on=["user_id", "movie_id"])
    assert pairs.empty
    assert model.profile["n"].sum() == len(model.ratings)


# ----------------------------------------------------------------- relevance scorers
def test_vectorized_svd_matches_surprise(split):
    train, _, _ = split
    svd = fit_svd(train)
    scorer = SVDScorer(svd)
    users, items = np.array([1, 50, 943, 99999]), np.array([1, 50, 1682, 424242])
    mat = scorer.score(users, items)
    for a, u in enumerate(users):
        for b, i in enumerate(items):
            assert mat[a, b] == pytest.approx(svd.predict(u, i).est, abs=1e-9)


def test_vectorized_knn_matches_surprise(split):
    train, _, _ = split
    sample = train.sample(20000, random_state=0)
    knn = UserKNNScorer(RatingIndex.build(sample))
    ref = KNNBasic(k=40, sim_options={"name": "cosine", "user_based": True}, verbose=False).fit(
        Dataset.load_from_df(sample[["user_id", "movie_id", "rating"]], Reader(rating_scale=(1, 5))).build_full_trainset())
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(300):
        u, i = rng.choice(knn.index.user_ids), rng.choice(knn.index.item_ids)
        diffs.append(abs(ref.predict(u, i).est - knn.score(np.array([u]), np.array([i]))[0, 0]))
    diffs = np.array(diffs)
    # identical except tie-breaking among equally similar k-th neighbours
    assert np.mean(diffs < 1e-4) >= 0.97


# ----------------------------------------------------------------- Stage 1
def test_user_profiles_shares_and_shrinkage():
    R = np.array([[5, 1, 0], [4, 0, 0]], float)
    G = np.array([[1, 0], [0, 1], [1, 1]], float)
    p = build_user_profiles(R, R > 0, G, shrinkage=5)
    assert p["share"].sum(axis=1) == pytest.approx([1, 1])
    assert p["share"][1] == pytest.approx([1, 0])
    # user 0: mean 3, genre0 deviation +2 over 1 rating -> 2/(1+5)
    assert p["affinity"][0, 0] == pytest.approx(2 / 6)
    assert p["affinity"][1, 0] == 0  # single-genre user rating at own mean
    assert p["n"].tolist() == [2, 1]


def test_missing_genre_movie_has_zero_profile_contribution():
    R = np.array([[5, 3]], float)
    G = np.array([[0, 0], [1, 0]], float)  # first movie has no genre info
    p = build_user_profiles(R, R > 0, G)
    assert p["share"][0] == pytest.approx([1, 0])


# ----------------------------------------------------------------- Stage 2
def test_segmentation_is_reproducible_and_validated(model, split, movies):
    seg = model.segmentation
    assert 3 <= seg.k <= 8
    assert {"k", "silhouette", "valid"} <= set(seg.selection[0])
    best = max((c for c in seg.selection if c["valid"]), key=lambda c: c["silhouette"])
    assert best["k"] == seg.k
    again = ADAFModel().fit(split[0], movies, svd_model=None)
    assert np.array_equal(again.user_segments, model.user_segments)


def test_segment_descriptions_are_data_driven(model):
    for info in model.segment_info:
        if info["segment"] == FALLBACK_SEGMENT:
            continue
        for genre in info["top_genres"]:
            assert info["genre_profile"][genre]["lift"] >= 1.15
            assert genre in info["label"] or len(info["top_genres"]) > 2


def test_sparse_users_assigned_to_fallback_segment():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(60, 4))
    n = np.full(60, 20)
    n[:3] = 2
    seg = segment_users(feats, n, range(3, 5), min_history=5)
    labels = seg.assign(feats, n)
    assert (labels[:3] == FALLBACK_SEGMENT).all()
    assert (labels[3:] >= 0).all()


# ----------------------------------------------------------------- Stage 3
def _toy_ratings():
    rows = []
    for u in range(1, 41):  # 40 users in segment 0
        rows += [(u, 1, 5), (u, 2, 3 if u % 2 else 4)]
        if u <= 2:
            rows.append((u, 3, 5))  # movie 3: only two ratings
    for m in range(10, 30):  # background movies give the prior something to fit
        for u in range(1, 41):
            if (u + m) % 3 == 0:
                rows.append((u, m, 4 if (u * m) % 5 < 3 else 2))
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])


def test_demand_categories_confidence_and_unrated_movies():
    r = _toy_ratings()
    seg = {u: 0 for u in r["user_id"]}
    items = np.array([1, 2, 3, 4] + list(range(10, 30)))
    d = estimate_demand(r, seg, items, [0, FALLBACK_SEGMENT], n_min=5).set_index(["segment", "movie_id"])
    m1, m3, m4 = d.loc[(0, 1)], d.loc[(0, 3)], d.loc[(0, 4)]
    assert m1["category"] == "strong" and m1["n"] == 40 and m1["k"] == 40
    assert m3["category"] == "insufficient"          # 2/2 positive is NOT promoted
    assert m3["raw_rate"] == 1.0 and m3["demand_lcb"] < m1["demand_lcb"]
    assert m4["n"] == 0 and m4["category"] == "insufficient"
    assert m4["demand"] == pytest.approx(m4["segment_base_rate"])  # prior, not zero demand
    assert 0 < m3["confidence"] < m1["confidence"] < 1
    assert (d["demand_lcb"] <= d["demand"] + 1e-12).all()


def test_sparse_segment_with_no_ratings_is_all_insufficient():
    r = _toy_ratings()
    seg = {u: 0 for u in r["user_id"]}
    d = estimate_demand(r, seg, np.array([1, 2]), [0, 1], n_min=5)
    empty = d[d["segment"] == 1]
    assert (empty["category"] == "insufficient").all() and (empty["n"] == 0).all()
    assert empty["demand"].notna().all()


def test_wilson_lower_bound_reference_values():
    lb = wilson_lower_bound(np.array([8.0, 0.0]), np.array([10.0, 0.0]), z=1.96)
    assert lb[0] == pytest.approx(0.4902, abs=1e-3)
    assert lb[1] == 0


# ----------------------------------------------------------------- Stage 4
def test_exposure_rate_normalizes_by_eligible_users():
    lists = np.array([[0], [0], [1]])
    cand = np.array([[1, 1], [1, 1], [0, 1]], bool)  # user 2 already rated item 0
    segs = np.array([0, 0, 1])
    exp = compute_exposure(lists, cand, segs, [0, 1, FALLBACK_SEGMENT])
    assert exp["rate"][0].tolist() == [1.0, 0.0]
    assert np.isnan(exp["rate"][1, 0]) and exp["rate"][1, 1] == 1.0  # unavailable != zero exposure
    assert exp["rate"][2].tolist() == pytest.approx([1.0, 1 / 3])


def test_exposure_gap_percentiles_and_evidence_filter():
    items = np.array([1, 2, 3])
    demand = pd.DataFrame({"segment": 0, "movie_id": items, "n": [50, 50, 1], "demand": [0.9, 0.4, 1.0],
                           "demand_lcb": [0.8, 0.3, 0.2], "raw_rate": [0.9, 0.4, 1.0], "confidence": [0.9, 0.9, 0.1],
                           "category": ["strong", "weak", "insufficient"]})
    exposure = {"rate": np.array([[0.0, 0.5, 0.0]]), "eligible": np.array([[10, 10, 10]]), "rec_count": np.array([[0, 5, 0]])}
    g = compute_gaps(demand, exposure, items, [0], n_min=5, gap_threshold=0.5).set_index("movie_id")
    # two assessable items -> mid-rank percentiles 0.75 / 0.25
    assert g.loc[1, "gap"] == pytest.approx(0.5) and g.loc[1, "is_opportunity"]
    assert g.loc[2, "gap"] == pytest.approx(-0.5) and not g.loc[2, "is_opportunity"]
    assert np.isnan(g.loc[3, "gap"]) and g.loc[3, "status"] == "insufficient_evidence"


def test_model_gap_report_is_consistent(model):
    opp = model.gaps[model.gaps["is_opportunity"]]
    assert len(opp) > 0
    assert (opp["category"] == "strong").all() and (opp["gap"] >= model.config.gap_threshold).all()
    assert model.gaps["gap"].dropna().between(-1, 1).all()


# ----------------------------------------------------------------- Stage 5
def test_rerank_with_zero_weights_equals_svd_order(model):
    svd_lists = top_k(model.relevance, ~model.index.M, 10)
    same = top_k(model.score_matrix(model.variant("adaf", 0.0, 0.0)), ~model.index.M, 10)
    assert np.array_equal(svd_lists, same)


def test_confident_gap_never_boosts_low_evidence_movies(model):
    for si, s in enumerate(model.segment_ids):
        cats = model.gaps[model.gaps["segment"] == s]["category"].to_numpy()
        assert (model.tables["gap_conf"][si][cats != "strong"] == 0).all()
    assert (model.tables["gap_conf"] >= 0).all() and (model.tables["gap_conf"] <= 1).all()


def test_combine_promotes_strong_gap_item():
    rel = np.array([[1.0, 0.9]])
    tables = {"demand_conf": np.array([[0.0, 0.0]]), "demand_raw": np.zeros((1, 2)),
              "gap_conf": np.array([[0.0, 1.0]]), "gap_raw": np.zeros((1, 2))}
    out = combine(rel, np.array([0]), tables, Variant("t", "confident", "confident", 0.0, 0.2))
    assert out["score"][0, 1] > out["score"][0, 0]


def test_empty_candidate_list_returns_no_items():
    scores = np.array([[3.0, 4.0]])
    assert (top_k(scores, np.zeros((1, 2), bool), 2) == -1).all()
    assert normalize_relevance(scores, np.zeros((1, 2), bool)).sum() == 0


def test_recommendations_exclude_rated_and_carry_components(model):
    out = model.recommend(1, 10)
    seen = set(model.ratings.loc[model.ratings["user_id"] == 1, "movie_id"])
    assert len(out["recommendations"]) == 10
    for r in out["recommendations"]:
        assert r["movie_id"] not in seen
        assert {"predicted_rating", "demand", "demand_confidence", "simulated_exposure", "exposure_gap", "adaf_score"} <= set(r)
    scores = [r["adaf_score"] for r in out["recommendations"]]
    assert scores == sorted(scores, reverse=True)
    for method in ("svd", "knn"):
        assert all(r["movie_id"] not in seen for r in model.recommend(1, 10, method=method)["recommendations"])


def test_explanations_are_generated_from_components(model):
    for r in model.recommend(13, 10)["recommendations"]:
        text = r["explanation"]
        if r["segment_ratings"]:
            assert f"{r['segment_positive']} of {r['segment_ratings']} raters" in text
        if r["svd_rank"] > r["rank"]:
            assert f"from SVD rank {r['svd_rank']} to {r['rank']}" in text


def test_unknown_user_and_genre_filter(model):
    with pytest.raises(KeyError):
        model.recommend(999999)
    recs = model.recommend(1, 5, genres=["Horror"])["recommendations"]
    assert recs and all("Horror" in r["genres"].split() for r in recs)


# ----------------------------------------------------------------- opportunities
def test_opportunity_analysis(model):
    res = model.opportunity_analysis(10)
    assert res["n_opportunities"] > 0
    assert sum(res["movie_quadrants"].values()) == len(model.item_ids)
    assert "insufficient evidence" in res["movie_quadrants"]
    assert (res["opportunities"]["category"] == "strong").all()
    assert res["opportunities"]["opportunity_score"].is_monotonic_decreasing


# ----------------------------------------------------------------- metrics
def test_ranking_metrics_hand_computed():
    lists = np.array([[1, 2, 3], [4, 5, 6]])
    res = ranking_metrics(lists, [{1, 3, 9}, {7}], 3)
    assert res["precision@3"] == pytest.approx((2 / 3 + 0) / 2)
    assert res["recall@3"] == pytest.approx((2 / 3 + 0) / 2)
    dcg = 1 + 1 / np.log2(4)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert res["ndcg@3"] == pytest.approx(dcg / idcg / 2)


def test_auc_gini_and_catalogue_metrics():
    scores = np.array([[0.9, 0.1, 0.5, 0.5]])
    cols, labels = [np.array([0, 1, 2, 3])], [np.array([1, 0, 1, 0])]
    assert ranking_auc(scores, cols, labels) == pytest.approx(roc_auc_score(labels[0], scores[0]))
    assert gini(np.array([1, 1, 1])) == pytest.approx(0)
    assert gini(np.array([0, 0, 10])) == pytest.approx(2 / 3)
    G = np.array([[1, 0], [0, 1], [1, 1], [1, 0]], float)
    pop = np.array([100.0, 50, 2, 1])
    tail = np.array([False, False, True, True])
    m = catalogue_metrics(np.array([[0, 2], [0, 3]]), G, pop, tail, np.ones(4, bool))
    assert m["catalog_coverage"] == pytest.approx(3 / 4)
    assert m["tail_coverage"] == pytest.approx(1.0)
    assert m["long_tail_share"] == pytest.approx(0.5)
    assert m["avg_rec_popularity"] == pytest.approx((100 + 2 + 100 + 1) / 4)
    assert m["intra_list_diversity"] == pytest.approx((0.5 + 0.0) / 2)


# ----------------------------------------------------------------- persistence
def test_save_and_load_reproduces_recommendations(model, tmp_path):
    path = model.save(tmp_path / "adaf.joblib")
    loaded = ADAFModel.load(path)
    assert loaded.recommend(1, 10) == model.recommend(1, 10)
    with pytest.raises(FileNotFoundError):
        ADAFModel.load(tmp_path / "missing.joblib")


# ----------------------------------------------------------------- API
@pytest.fixture
def client(model, monkeypatch):
    monkeypatch.setattr(api_module, "get_adaf", lambda: model)
    with api_module.create_app().test_client() as c:
        yield c


def test_api_adaf_recommendations_schema(client):
    resp = client.post("/api/adaf/recommendations", json={"user_id": 1, "limit": 5})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["user_id"] == 1 and "segment_label" in body
    rec = body["recommendations"][0]
    for key in ("movie_id", "title", "predicted_rating", "demand", "demand_confidence", "simulated_exposure",
                "exposure_gap", "adaf_score", "explanation"):
        assert key in rec


def test_api_compare_and_dashboards(client):
    body = client.post("/api/adaf/compare", json={"user_id": 1, "limit": 3}).get_json()
    assert len(body["svd"]) == len(body["knn"]) == len(body["adaf"]) == 3
    assert client.get("/api/adaf/segments").get_json()["k"] >= 3
    assert client.get("/api/adaf/demand?segment=0&category=strong&limit=5").status_code == 200
    gaps = client.get("/api/adaf/exposure-gaps?opportunities_only=true&limit=5").get_json()
    assert all(r["is_opportunity"] for r in gaps["rows"])
    assert client.get("/api/adaf/opportunities?limit=3").status_code == 200


@pytest.mark.parametrize("payload,status", [
    ([], 400), ({"user_id": 0}, 400), ({"user_id": 1, "limit": 31}, 400),
    ({"user_id": 1, "genres": ["Nope"]}, 400), ({"user_id": 999999}, 404),
])
def test_api_adaf_rejects_bad_requests(client, payload, status):
    resp = client.post("/api/adaf/recommendations", json=payload)
    assert resp.status_code == status and "error" in resp.get_json()


@pytest.mark.parametrize("url", ["/api/adaf/demand?segment=99", "/api/adaf/demand?limit=abc", "/api/adaf/demand?category=bad"])
def test_api_adaf_rejects_bad_queries(client, url):
    assert client.get(url).status_code == 400


def test_api_returns_503_without_artifact(monkeypatch):
    def missing():
        raise FileNotFoundError("ADAF-Rec artifact not found")
    monkeypatch.setattr(api_module, "get_adaf", missing)
    with api_module.create_app().test_client() as c:
        assert c.get("/api/adaf/segments").status_code == 503


# ----------------------------------------------------------------- integration
def test_full_pipeline_end_to_end_on_trainval(split, movies):
    """MovieLens ratings -> profiles -> segments -> demand -> exposure/gaps -> re-ranking -> evaluation."""
    from api.adaf.experiments import Evaluator
    train, val, test = split
    m = ADAFModel(ADAFConfig(w_demand=0.05, w_gap=0.15)).fit(pd.concat([train, val]), movies)
    ev = Evaluator(m, test)
    base = ev.evaluate(m.relevance)
    adaf = ev.evaluate(m.score_matrix(m.config.variant()))
    for res in (base, adaf):
        assert 0 <= res["ndcg@10"] <= 1 and 0 < res["catalog_coverage"] <= 1
    assert adaf != base
    rec = m.recommend(int(test["user_id"].iloc[0]))
    assert len(rec["recommendations"]) == 10
