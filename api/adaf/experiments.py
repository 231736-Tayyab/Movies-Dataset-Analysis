"""Leakage-safe ADAF-Rec experiments: tuning on validation, final test evaluation, ablations.

Protocol (seed 42, per-user temporal 70/10/20 split):
  Tuning : every model/stage fitted on TRAIN only -> weights chosen on VALIDATION.
  Final  : every model/stage refitted on TRAIN+VALIDATION -> evaluated once on TEST.
Test ratings never touch fitting, segmentation, demand, exposure or weight selection.

Run:  python -m api.adaf.experiments
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from api.model import load_ratings
from api.adaf.data import LIKE_THRESHOLD, SPLIT_SEED, check_no_leakage, load_movies, temporal_split
from api.adaf.metrics import catalogue_metrics, exposure_demand_metrics, mae, ranking_auc, ranking_metrics, rmse
from api.adaf.pipeline import REPORT_DIR, VARIANT_LABELS, VARIANT_MODES, ADAFConfig, ADAFModel
from api.adaf.scoring import fit_svd
from api.adaf.stages import top_k

WEIGHT_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
MAX_NON_RELEVANCE = 0.5      # relevance keeps at least half of the score
NDCG_TOLERANCE = 0.02        # accept at most a 2% relative NDCG@K loss vs SVD on validation


class Evaluator:
    """Evaluates score matrices from one fitted ADAFModel against held-out ratings."""

    def __init__(self, model: ADAFModel, held_out: pd.DataFrame):
        self.m = model
        k = model.config.k
        self.k = k
        self.cand = ~model.index.M
        col = {int(i): j for j, i in enumerate(model.item_ids)}
        held = held_out[held_out["movie_id"].isin(col)]
        by_user = {u: g for u, g in held.groupby("user_id")}
        self.rows, self.relevant, self.cols, self.labels = [], [], [], []
        for r, u in enumerate(model.user_ids):
            g = by_user.get(u)
            if g is None:
                continue
            c = g["movie_id"].map(col).to_numpy()
            lab = (g["rating"].to_numpy() >= LIKE_THRESHOLD).astype(int)
            rel = set(c[lab == 1].tolist())
            if rel:
                self.rows.append(r), self.relevant.append(rel)
            self.cols.append((r, c)), self.labels.append(lab)
        self.rows = np.array(self.rows)
        self.held = held_out
        seg_rows = model.seg_rows(model.user_segments)
        self.seg_rows = seg_rows
        piv = model.demand.pivot(index="segment", columns="movie_id", values="demand_lcb").reindex(index=model.segment_ids, columns=model.item_ids)
        cat = model.demand.pivot(index="segment", columns="movie_id", values="category").reindex(index=model.segment_ids, columns=model.item_ids)
        self.demand_lcb, self.strong = piv.to_numpy(), (cat == "strong").to_numpy()

    def lists(self, scores: np.ndarray) -> np.ndarray:
        return top_k(scores, self.cand, self.k)

    def evaluate(self, scores: np.ndarray) -> dict[str, float]:
        lists = self.lists(scores)
        out = ranking_metrics(lists[self.rows], self.relevant, self.k)
        rows = np.array([r for r, _ in self.cols])
        out["ranking_auc"] = ranking_auc(scores[rows], [c for _, c in self.cols], self.labels)
        out.update(catalogue_metrics(lists, self.m.G, self.m.popularity, self.m.tail, self.cand.any(axis=0)))
        out.update(exposure_demand_metrics(lists, self.seg_rows, self.demand_lcb, self.strong, self.m.tail, len(self.m.segment_ids)))
        return out

    def rating_metrics(self, scorer: str, knn_matrix: np.ndarray | None = None) -> dict[str, float]:
        """Pointwise rating-prediction metrics on all held-out ratings (incl. items unknown to the model)."""
        y, p = [], []
        col = {int(i): j for j, i in enumerate(self.m.item_ids)}
        for u, g in self.held.groupby("user_id"):
            items = g["movie_id"].to_numpy()
            if scorer == "svd":
                est = self.m.svd.score(np.array([u]), items)[0]
            else:
                full = knn_matrix[self.m.index.user_row(int(u))]
                est = np.array([full[col[i]] if i in col else self.m.knn.global_mean for i in items])
            y.extend(g["rating"].tolist()), p.extend(est.tolist())
        y, p = np.array(y), np.array(p)
        from sklearn.metrics import roc_auc_score
        return {"rmse": rmse(y, p), "mae": mae(y, p), "rating_roc_auc": float(roc_auc_score(y >= LIKE_THRESHOLD, p))}


def tune(model: ADAFModel, ev: Evaluator) -> tuple[dict, pd.DataFrame]:
    """Grid-search weights per variant on validation; select by the documented rule:
    maximise tail coverage subject to NDCG@K >= (1 - NDCG_TOLERANCE) * SVD NDCG@K."""
    base = ev.evaluate(model.relevance)
    ndcg_key = f"ndcg@{model.config.k}"
    floor = (1 - NDCG_TOLERANCE) * base[ndcg_key]
    rows, selected = [], {}
    for key, (d, g) in VARIANT_MODES.items():
        if key == "svd":
            continue
        wd_grid = WEIGHT_GRID if d != "none" else (0.0,)
        wg_grid = WEIGHT_GRID if g != "none" else (0.0,)
        best = None
        for wd, wg in itertools.product(wd_grid, wg_grid):
            if wd + wg > MAX_NON_RELEVANCE or (wd == 0 and wg == 0):
                continue
            res = ev.evaluate(model.score_matrix(model.variant(key, wd, wg)))
            feasible = res[ndcg_key] >= floor
            rows.append({"variant": key, "w_demand": wd, "w_gap": wg, "feasible": feasible, **res})
            rank = (feasible, res["tail_coverage"] if feasible else res[ndcg_key], res[ndcg_key])
            if best is None or rank > best[0]:
                best = (rank, wd, wg, feasible)
        selected[key] = {"w_demand": best[1], "w_gap": best[2], "feasible": bool(best[3])}
    return {"svd_validation": base, "ndcg_floor": floor, "selected": selected}, pd.DataFrame(rows)


def sensitivity_n_min(train: pd.DataFrame, val: pd.DataFrame, movies: pd.DataFrame, svd, cfg: ADAFConfig) -> list[dict]:
    out = []
    for n_min in (3, 5, 10, 20):
        m = ADAFModel(replace(cfg, n_min=n_min)).fit(train, movies, svd_model=svd)
        ev = Evaluator(m, val)
        res = ev.evaluate(m.score_matrix(m.variant("adaf")))
        out.append({"n_min": n_min, "opportunities": int(m.gaps["is_opportunity"].sum()), **res})
    return out


def run(save: bool = True) -> dict:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ratings, movies = load_ratings(), load_movies()
    train, val, test = temporal_split(ratings)
    trainval = pd.concat([train, val], ignore_index=True)
    leakage = {
        "train_vs_validation": check_no_leakage(train, val),
        "train_vs_test": check_no_leakage(train, test),
        "trainval_vs_test": check_no_leakage(trainval, test),
    }
    assert all(v["passed"] for v in leakage.values()), leakage
    cfg = ADAFConfig()

    # ---------------- tuning phase (train -> validation)
    svd_train = fit_svd(train)
    m_tune = ADAFModel(cfg).fit(train, movies, svd_model=svd_train)
    ev_val = Evaluator(m_tune, val)
    tuning, grid = tune(m_tune, ev_val)
    sens = sensitivity_n_min(train, val, movies, svd_train, cfg)
    sel = tuning["selected"]["adaf"]
    final_cfg = replace(cfg, w_demand=sel["w_demand"], w_gap=sel["w_gap"])

    # ---------------- final phase (train+validation -> test)
    m_final = ADAFModel(final_cfg).fit(trainval, movies, svd_model=fit_svd(trainval))
    leakage["final_model_fitting_rows"] = int(len(m_final.ratings))
    leakage["final_model_contains_test_pairs"] = int(
        len(m_final.ratings.merge(test[["user_id", "movie_id"]], on=["user_id", "movie_id"])))
    ev_test = Evaluator(m_final, test)
    results = {}
    results["svd"] = {**ev_test.evaluate(m_final.relevance), **ev_test.rating_metrics("svd")}
    knn_matrix = m_final.knn.score_all()
    results["knn"] = {**ev_test.evaluate(knn_matrix), **ev_test.rating_metrics("knn", knn_matrix)}
    for key in VARIANT_MODES:
        if key == "svd":
            continue
        w = tuning["selected"][key]
        results[key] = ev_test.evaluate(m_final.score_matrix(m_final.variant(key, w["w_demand"], w["w_gap"])))
        results[key]["weights"] = w

    # segment-level analysis
    seg_rows = []
    svd_lists, adaf_lists = ev_test.lists(m_final.relevance), ev_test.lists(m_final.score_matrix(m_final.config.variant()))
    for s in m_final.segment_info:
        rows = np.where(m_final.user_segments == s["segment"])[0]
        if len(rows) == 0:
            continue
        mask = np.isin(ev_test.rows, rows)
        rel = [r for r, keep in zip(ev_test.relevant, mask) if keep]
        entry = {"segment": s["segment"], "label": s["label"], "users": int(len(rows)), "evaluated_users": int(mask.sum())}
        for name, lists in (("svd", svd_lists), ("adaf", adaf_lists)):
            if mask.sum():
                entry[f"{name}_ndcg"] = ranking_metrics(lists[ev_test.rows[mask]], rel, final_cfg.k)[f"ndcg@{final_cfg.k}"]
            flat = lists[rows].ravel()
            entry[f"{name}_long_tail_share"] = float(m_final.tail[flat[flat >= 0]].mean())
        seg_rows.append(entry)

    # examples
    examples = []
    for u in (1, 13, 405):
        if m_final.index.user_row(u) is None:
            continue
        a = m_final.recommend(u, method="adaf")
        b = m_final.recommend(u, method="svd")
        examples.append({"user_id": u, "segment": a["segment_label"],
                         "svd": [r["title"] for r in b["recommendations"]],
                         "adaf": [{"title": r["title"], "svd_rank": r["svd_rank"], "explanation": r["explanation"]} for r in a["recommendations"]]})

    opp = m_final.opportunity_analysis(limit=25)
    report = {
        "protocol": {
            "split": "per-user temporal: oldest 70% train, next 10% validation, latest 20% test",
            "random_seed": SPLIT_SEED, "svd_params_seed": 42, "kmeans_seed": cfg.seed,
            "sizes": {"train": len(train), "validation": len(val), "test": len(test)},
            "candidates": "all movies seen in the fitting data and not yet rated by the user",
            "relevance": f"held-out rating >= {LIKE_THRESHOLD}", "k": cfg.k,
            "weight_selection": f"max validation tail coverage s.t. NDCG@{cfg.k} >= {1 - NDCG_TOLERANCE:.0%} of SVD; w_demand + w_gap <= {MAX_NON_RELEVANCE}",
            "exposure_note": "Exposure is simulated from generated top-K lists; MovieLens has no impression logs.",
        },
        "leakage_checks": leakage,
        "segmentation": {"k": m_final.segmentation.k, "selection": m_final.segmentation.selection,
                         "segments": [{k: v for k, v in s.items() if k != "genre_profile"} for s in m_final.segment_info]},
        "tuning": {**tuning, "sensitivity_n_min": sens},
        "selected_config": asdict(final_cfg),
        "test_results": results, "labels": {**VARIANT_LABELS, "knn": "User-based cosine KNN"},
        "segment_analysis": seg_rows, "examples": examples,
        "opportunity_summary": {k: v for k, v in opp.items() if k != "opportunities"},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    if save:
        (REPORT_DIR / "evaluation.json").write_text(json.dumps(report, indent=2, default=_json_default))
        (REPORT_DIR / "selected_config.json").write_text(json.dumps(asdict(final_cfg), indent=2))
        grid.to_csv(REPORT_DIR / "validation_grid.csv", index=False)
        pd.DataFrame(results).T.drop(columns=["weights"], errors="ignore").to_csv(REPORT_DIR / "test_results.csv")
        opp["opportunities"].to_csv(REPORT_DIR / "opportunities_trainval.csv", index=False)
        _charts(report, grid)
    return report


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _charts(report: dict, grid: pd.DataFrame) -> None:
    res, k = report["test_results"], report["protocol"]["k"]
    order = ["svd", "knn", "svd_raw_demand", "svd_raw_gap", "svd_conf_demand", "svd_conf_gap", "adaf_no_confidence", "adaf"]
    short = {"svd": "SVD", "knn": "KNN", "svd_raw_demand": "+raw D", "svd_raw_gap": "+raw gap", "svd_conf_demand": "+conf D",
             "svd_conf_gap": "+conf gap", "adaf_no_confidence": "ADAF no-conf", "adaf": "ADAF-Rec"}
    metrics = [f"ndcg@{k}", f"precision@{k}", "tail_coverage", "long_tail_share", "catalog_coverage", "hdlp_exposure_share"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, met in zip(axes.ravel(), metrics):
        vals = [res[o][met] for o in order]
        ax.bar([short[o] for o in order], vals, color=["#7a869a"] * 2 + ["#b8c4d6"] * 5 + ["#2f6fdf"])
        ax.set_title(met), ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Test-set comparison and ablations (temporal split)")
    fig.tight_layout(), fig.savefig(REPORT_DIR / "comparison.png", dpi=110), plt.close(fig)

    full = grid[grid["variant"] == "adaf"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, met in zip(axes, [f"ndcg@{k}", "tail_coverage"]):
        piv = full.pivot(index="w_demand", columns="w_gap", values=met)
        im = ax.imshow(piv.values, origin="lower", cmap="viridis")
        ax.set_xticks(range(len(piv.columns)), piv.columns), ax.set_yticks(range(len(piv.index)), piv.index)
        ax.set_xlabel("w_gap"), ax.set_ylabel("w_demand"), ax.set_title(f"Validation {met}")
        fig.colorbar(im, ax=ax)
    fig.tight_layout(), fig.savefig(REPORT_DIR / "sensitivity.png", dpi=110), plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([short[o] for o in order], [res[o]["avg_rec_popularity"] for o in order], color="#d9822b")
    ax.set_ylabel("Avg. rating count of recommended movies"), ax.set_title("Popularity bias (lower = less popular)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(), fig.savefig(REPORT_DIR / "popularity.png", dpi=110), plt.close(fig)


if __name__ == "__main__":
    rep = run()
    k = rep["protocol"]["k"]
    print(f"Leakage checks: {rep['leakage_checks']}")
    print(f"Segments: k={rep['segmentation']['k']}; selected weights: {rep['selected_config']['w_demand']}, {rep['selected_config']['w_gap']}")
    cols = [f"ndcg@{k}", f"precision@{k}", f"recall@{k}", "ranking_auc", "catalog_coverage", "tail_coverage", "long_tail_share", "avg_rec_popularity", "hdlp_exposure_share"]
    print(pd.DataFrame(rep["test_results"]).T[cols].astype(float).round(4).to_string())
    print(f"Runtime {rep['runtime_seconds']}s. Reports in {REPORT_DIR}")
