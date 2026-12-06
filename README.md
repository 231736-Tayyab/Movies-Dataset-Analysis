# MovieLens 100K Recommendation Research App

This project compares collaborative-filtering baselines from the research work, selects a deterministic SVD model, and adds a full-stack interface for local inference. It includes both the original Streamlit app and a Flask + Angular application.

## Research and model

The notebook, [movieData.ipynb](./movieData.ipynb), compares Surprise SVD and user-based cosine KNN on MovieLens 100K using an 80/20 split and the like threshold `rating >= 4`. Its recorded comparison reports SVD ROC-AUC 77.44% and KNN ROC-AUC 72.69%; KNN has a slightly higher F1 score (53.18% vs. 51.97%). The new-model feature is SVD-based item-factor similarity, exposed in the Streamlit UI alongside recommendations for a new user.

This is a partial, educational comparison rather than a reproduction of every experiment in the 2025 paper: the paper also evaluates SVD++, co-clustering, neural and graph models, and ranking metrics such as NDCG@10, while the notebook reports thresholded classification metrics for SVD and KNN. The paper reports that neural and graph approaches can improve results on larger datasets and that traditional models remain practical baselines for smaller datasets.

The new API artifact is a fitted Surprise SVD model trained on all available MovieLens ratings. It uses `n_factors=100`, `n_epochs=20`, `lr_all=0.005`, `reg_all=0.02`, and `random_state=42`. Rating regression is the model's prediction task; a score of 4 or higher is displayed as likely to be liked. See [model_metadata.json](./model_metadata.json) for the input schema and provenance.

The associated Scientific Reports paper is [Collaborative filtering models: an experimental and detailed comparative study](https://doi.org/10.1038/s41598-025-15096-4). The supplied review paper, *From Bias to Fairness: Mitigating Popularity Bias in LLM-Based Recommendation Systems via Supervised Fine-Tuning and Direct Preference Optimization*, studies Qwen2.5 fine-tuning on MovieLens. It is background only here: this project does not implement or claim those LLM, SFT, DPO, or fairness results.

## Dataset

MovieLens 100K contains 100,000 ratings from 943 users across 1,682 movies. `u.data` provides tab-separated `user_id`, `movie_id`, `rating`, and `timestamp` fields; `movielens_100k.csv` provides movie titles, years, and genres. The project retains the original MovieLens IDs and 1-to-5 rating scale.

## Full-stack architecture

```text
Angular browser (localhost:4200)
     | /api via development proxy
     v
Flask API (127.0.0.1:5000)
     | catalog and ratings + fitted Surprise SVD
     v
rating prediction / personalized recommendations

GitHub Actions -> Python API tests + Angular production build
               -> GitHub Pages (static Angular interface only)
```

GitHub Pages cannot run this Python API. On Pages the Angular interface explicitly switches to a sample-only demo; actual predictions are available when the local Flask API and Angular development server are both running.

## Windows setup and run

Use Python 3.12 and Node.js 24 or a compatible runtime. The checked-in frontend uses Angular 21 because the installed Node.js 24.13 runtime is below Angular 22's minimum Node.js 24.15 requirement. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r Requirements.txt
```

Train and save the deterministic model artifact once (re-run after changing the model or ratings):

```powershell
python -m api.train_model
```

Start the Flask API in Terminal 1 and leave it running:

```powershell
python -m api.app
```

In Terminal 2:

```powershell
cd frontend
npm ci
npm start
```

Open <http://localhost:4200>. The Angular development proxy forwards `/api` requests to Flask. The From the repository root, the API accepts the example in [sample_payload.json](./sample_payload.json):

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/predict -Method Post -ContentType "application/json" -InFile .\sample_payload.json
```

API endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service and model information |
| `GET` | `/api/catalog` | Movie, user, genre, and year-range options |
| `POST` | `/api/predict` | Predict a rating for `{"user_id": 1, "movie_id": 1}` |
| `POST` | `/api/recommendations` | Recommend unseen movies with optional genre, year, and popularity filters |
| `POST` | `/api/adaf/recommendations` | ADAF-Rec list for `{"user_id": 1, "limit": 10, "genres": []}` with every score component and an explanation |
| `POST` | `/api/adaf/compare` | SVD, user-KNN and ADAF-Rec lists for the same user (same body) |
| `GET` | `/api/adaf/segments` | Audience segments, sizes, genre profiles, silhouette scores for each candidate k |
| `GET` | `/api/adaf/demand?segment=0&category=strong&limit=50` | Movie x segment demand table |
| `GET` | `/api/adaf/exposure-gaps?segment=0&opportunities_only=true&limit=50` | Demand vs simulated exposure |
| `GET` | `/api/adaf/opportunities?limit=30` | Catalogue opportunities, popularity/demand quadrants, underserved segments and genres |
| `GET` | `/api/adaf/evaluation` | Saved test-set comparison, ablations, leakage checks (`reports/adaf/evaluation.json`) |

The app validates identifiers, query ranges, genre values, and result limits; errors are returned as JSON. The development server binds to loopback only.

## ADAF-Rec: Audience-Demand-Aware Recommendation

ADAF-Rec extends the existing SVD recommender. It finds movies that a taste segment of users demonstrably likes but that SVD's top-10 lists rarely show to that segment. It then re-ranks SVD output using that evidence, with statistical confidence checks so that weakly supported movies are not promoted. SVD and user-KNN stay in the project as baselines.

### Pipeline

```text
u.data ratings (fitting split only)
  -> Stage 1  user preference profiles     api/adaf/stages.py  build_user_profiles
  -> Stage 2  audience segmentation        segment_users / describe_segments
  -> Stage 3  segment demand + confidence  estimate_demand
  -> SVD baseline top-K lists              top_k (existing SVD params / artifact)
  -> Stage 4  simulated exposure + gaps    compute_exposure / compute_gaps
  -> Stage 5  confidence-aware re-ranking  segment_component_tables / combine
  -> recommendations + explanations, catalogue opportunities, evaluation
```

| File | Responsibility |
| --- | --- |
| `api/adaf/data.py` | Loads the data, encodes genres, makes the per-user temporal split, runs the leakage checks |
| `api/adaf/scoring.py` | Vectorized SVD and user-cosine KNN that reproduce Surprise's prediction rules |
| `api/adaf/stages.py` | The five stages |
| `api/adaf/pipeline.py` | `ADAFModel`: fit, recommend, explain, reports, opportunity analysis, save/load |
| `api/adaf/metrics.py` | Relevance, catalogue, diversity and exposure metrics |
| `api/adaf/experiments.py` | Validation tuning, test evaluation, ablations, sensitivity analysis, charts |
| `api/train_adaf.py` | Fits the serving artifact `models/adaf_rec.joblib` |

**Stage 1: preference modelling.** Each user is described by (a) the **genre share**: the fraction of their rating activity in each genre, where a multi-genre movie splits one unit evenly across its genres; and (b) the **genre affinity**: the mean of their mean-centred ratings in that genre, shrunk toward 0 with 5 pseudo-ratings (`sum(r - mean_u) / (n_ug + 5)`). The shrinkage keeps sparse users from getting extreme profiles. Genres attached to fewer than 30 movies (News, Talk-Show, Short, Film-Noir) are dropped. Movies with no genre information contribute nothing. SVD remains the relevance model.

**Stage 2: segmentation.** K-Means runs on the standardized profiles of users with at least 5 ratings. k is chosen from 3–8 by silhouette score, rejecting any k that produces a cluster smaller than 3% of users. The seed is 42. Users below 5 ratings fall back to a global "all users" segment. Each label (for example "Action-Thriller-oriented audience") comes from the genres whose activity share is at least 1.15× the population share and that the segment does not rate below its own average. If no genre qualifies, the segment is labelled "Mixed-genre audience". Silhouette scores are low (about 0.065 at the selected k = 3), so these are soft taste tendencies rather than sharply separated groups. The scores are reported in `/api/adaf/segments`.

**Stage 3: demand estimation.** Demand(m, s) is the probability that a user in segment s rates movie m 4 or 5. It is estimated with a Beta-Binomial model whose prior is fitted separately for each segment by empirical Bayes. The prior mean μ_s is the segment's pooled positive rate. The prior strength κ_s comes from the method of moments: the between-movie variance after removing the binomial sampling variance. Outputs:
- `demand`: the posterior mean.
- `demand_lcb`: the posterior 5th percentile. This is the confidence-adjusted demand.
- `confidence`: `n / (n + κ_s)`.
- The Wilson lower bound, reported for comparison.

Categories: **insufficient** (fewer than 5 segment ratings), **strong** (`demand_lcb > μ_s`, i.e. at least 95% posterior probability of beating the segment's typical rate), **potential** (posterior mean above μ_s but not credible) and **weak**. A movie that nobody in a segment has rated gets the prior and the label "insufficient". It is never treated as proven zero demand.

**Stage 4: exposure-gap detection.** MovieLens has no impression logs, so exposure is **simulated** from SVD top-10 lists over every user's unrated movies:
- `exposure_rate(m, s)` = (number of users in s whose list contains m) / (number of users in s for whom m was a candidate). This controls for segment size, list length and availability. A movie a user already rated cannot be shown to them.

Demand (about 0.5 scale) and exposure (about 10/1,600 scale) cannot be subtracted directly. So within each segment, over the same assessable set (eligible for at least one user and at least 5 segment ratings), both are converted to mid-rank percentiles:
- `gap = pct(demand_lcb) − pct(exposure)`, in [−1, 1].

Movies outside the assessable set get no gap and are labelled `insufficient_evidence` or `unavailable`. An **opportunity** must meet all of: strong demand, gap ≥ 0.5, and exposure at or below the segment median.

**Stage 5: re-ranking.** `score = w_rel·relevance + w_demand·D + w_gap·G`, with `w_rel = 1 − w_demand − w_gap ≥ 0.5`. The components:
- **relevance**: the SVD prediction, min-max scaled over the user's candidate movies.
- **D**: the within-segment percentile of `demand_lcb`.
- **G**: `max(gap, 0) × confidence`, and zero unless demand is *strong*. A large gap alone can never promote an unreliable movie.

Raw popularity is never added. Weights are tuned on validation only. Every recommendation returns its components and an explanation assembled from them: segment evidence counts, positive rate against the segment average, simulated exposure, the gap, the confidence category, and the move from its SVD rank.

**Catalogue opportunities.** `opportunity_score = max(gap,0) × confidence × (demand_lcb − μ_s)/(1 − μ_s)`. Every movie is placed in one of: low/high popularity × high/low demand, or "insufficient evidence". Popularity tiers use the 20% most-rated movies as "head". Segments are ranked by how few baseline slots go to movies they strongly demand. Genres are ranked by baseline slot share ÷ credible demand share.

### Evaluation protocol and results

- **Split:** per-user temporal split. The oldest 70% of each user's ratings form train, the next 10% validation, the latest 20% test. Seed 42 for SVD, K-Means and tie-breaking.
- **Tuning:** every stage is fitted on train, and weights are chosen on validation. The weight grid is {0, 0.05, …, 0.3} with `w_demand + w_gap ≤ 0.5`. Rule: maximise validation tail coverage subject to NDCG@10 ≥ 98% of SVD's.
- **Final test:** every stage is refitted on train + validation and evaluated once on test.
- **Leakage checks:** no shared (user, movie) pairs and no fitting rating later than a held-out rating. The checks are recorded in `evaluation.json`.
- **Candidates:** all movies in the fitting data that the user has not rated.
- **Relevant:** test ratings ≥ 4.

Test results (K = 10) from `reports/adaf/test_results.csv`:

| Method | NDCG@10 | P@10 | R@10 | Ranking AUC | Coverage | Tail cov. | Long-tail share | Avg. pop. | HDLP share | Demand–exposure ρ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SVD | 0.0544 | 0.0449 | 0.0375 | 0.697 | 16.3% | 7.8% | 16.6% | 172.0 | 8.5% | 0.30 |
| User KNN | 0.0005 | 0.0007 | 0.0003 | 0.695 | 2.8% | 3.1% | 99.9% | 1.3 | 0.03% | −0.70 |
| SVD + raw demand | 0.0537 | 0.0447 | 0.0371 | 0.698 | 15.1% | 6.8% | 16.8% | 171.5 | 9.0% | |
| SVD + raw gap | 0.0515 | 0.0422 | 0.0359 | 0.692 | 22.5% | 12.7% | 24.6% | 158.7 | 9.4% | |
| SVD + confidence-aware demand | 0.0556 | 0.0455 | 0.0375 | 0.698 | 14.6% | 6.1% | 14.2% | 178.5 | 8.7% | |
| SVD + confidence-aware gap | 0.0551 | 0.0455 | 0.0381 | 0.695 | 17.2% | 7.5% | 16.7% | 173.4 | 10.2% | |
| SVD + demand + gap (no confidence) | 0.0500 | 0.0409 | 0.0343 | 0.693 | 22.1% | 12.7% | 26.2% | 155.8 | 9.9% | |
| **ADAF-Rec** | **0.0551** | **0.0455** | **0.0381** | 0.695 | 17.2% | 7.5% | 16.7% | 173.4 | **10.2%** | **0.51** |

Rating prediction (test): SVD RMSE 0.986, MAE 0.781, ROC-AUC 0.784. KNN RMSE 1.070, MAE 0.850, ROC-AUC 0.735. ADAF-Rec does not change rating predictions, so RMSE/MAE do not apply to it.

What these results do and do not show:
- Against SVD, ADAF-Rec raised NDCG@10 by 1.3%, Precision@10 by 1.3% and Recall@10 by 1.6%. It also raised catalogue coverage (16.3% → 17.2%), exposure of high-demand low-popularity movies (8.5% → 10.2% of slots; 53 → 69 distinct movies) and demand–exposure alignment (ρ 0.30 → 0.51). It lowered exposure Gini (0.967 → 0.959) and cross-segment disparity (0.58 → 0.52).
- Tail coverage fell slightly (7.8% → 7.5%), and the average popularity of recommended movies rose slightly (172 → 173). The variants without confidence reach much higher tail coverage, but they lose 5–8% NDCG because they promote poorly supported movies. That trade-off is what the confidence gating exists to prevent.
- **Validation selected `w_demand = 0`** for the complete model. Adding the separate demand term did not raise tail coverage within the NDCG tolerance. The selected ADAF-Rec therefore produces the same ranking as "SVD + confidence-aware gap". Demand and confidence still drive it through the gap's gating and weighting. This is an outcome of the experiment, not a design choice.
- These are single-split results without significance testing. The differences between SVD and ADAF-Rec are small.
- KNNBasic's top-N lists are dominated by movies that only one or two neighbours rated 5, which is the known weakness of unnormalised KNN for ranking. Its rating metrics are reasonable.
- Sensitivity analyses: the full validation weight grid is in `validation_grid.csv` and `sensitivity.png`. `n_min` ∈ {3, 5, 10, 20} changes NDCG@10 only between 0.0330 and 0.0336, while opportunities drop from 42 to 13. See `evaluation.json`.

### Metric definitions

- **Precision/Recall/F1/NDCG@K:**
  - Precision = |list ∩ relevant| / K.
  - Recall = |list ∩ relevant| / |relevant|.
  - NDCG uses binary gains and log2 discounting.
  - All four are averaged over users with at least one relevant test item.
- **Ranking AUC:** the mean per-user AUC of the ranking score at separating liked from not-liked test items. It applies to every method.
- **RMSE/MAE/rating ROC-AUC:** pointwise metrics on all test ratings, for rating predictors only.
- **Catalog coverage:** distinct recommended movies ÷ candidate movies.
- **Tail coverage:** the same, restricted to tail movies (outside the 20% most-rated).
- **Long-tail share:** the fraction of recommendation slots filled by tail movies.
- **Avg. popularity:** the mean fitting-data rating count of recommended movies.
- **Intra-list diversity:** the mean pairwise genre Jaccard distance within a list.
- **Genre diversity:** distinct genres per list.
- **Exposure Gini:** the Gini coefficient of recommendation counts per movie.
- **Demand–exposure alignment:** the mean over segments of the Spearman ρ between a movie's segment `demand_lcb` and its slot count in that segment.
- **Segment disparity:** max − min, across segments, of the share of slots spent on movies the segment strongly demands.
- **HDLP share:** the share of slots given to movies that are strongly demanded by the user's own segment and are in the tail.

All exposure metrics describe **simulated lists** and say nothing about real-world exposure fairness.

### Limitations

- MovieLens 100K is small: 943 users, mostly from 1997–98, with explicit ratings.
- Positive feedback is an explicit rating threshold, not consumption.
- There are no impression logs, so "exposure" means position in this project's own SVD lists, not what a platform showed users. A real deployment would need logged impressions, and would have to handle position bias and feedback loops.
- Segments are weakly separated (low silhouette).
- The serving artifact is fitted on all ratings, so the API's demand tables include ratings that the offline test held out. Only the offline experiments are leakage-controlled.
- New users without ratings cannot be served by ADAF-Rec. Known users with fewer than 5 ratings use the global segment.

### Train, evaluate and run ADAF-Rec

From the repository root, with the virtual environment active:

```powershell
python -m api.train_model
```

```powershell
python -m api.adaf.experiments
```

```powershell
python -m api.train_adaf
```

The experiments take about 1.5–2 minutes. They write `reports/adaf/` (`evaluation.json`, `test_results.csv`, `validation_grid.csv`, `opportunities_trainval.csv`, `selected_config.json`, plus `comparison.png`, `sensitivity.png` and `popularity.png`). Training the serving artifact takes about 10 seconds: it reuses `models/movielens_svd` and the validation-selected weights and writes `models/adaf_rec.joblib`. The API loads that artifact once per process and never retrains on a request.

Then start Flask (`python -m api.app`) and Angular (`cd frontend`, `npm start`). The **Audience demand & exposure** panel below the existing forms has six tabs: Compare (SVD vs KNN vs ADAF-Rec with explanations), Audience segments, Demand, Exposure gaps, Opportunities and Evaluation. Streamlit (`streamlit run App.py`) has the same views in its **🎯 ADAF-Rec** tab. The static GitHub Pages build shows a notice instead of sample values, because the dashboards need the Python API.

Example request:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/adaf/recommendations -Method Post -ContentType "application/json" -Body '{"user_id": 1, "limit": 5}'
```

## Docker and Compose (Lab 13)

`Dockerfile` (repository root) builds the Flask API image. It copies the code, data and pre-trained `models/` and `reports/`, and listens on `0.0.0.0:5000` via `FLASK_HOST`. `frontend/Dockerfile` runs the Angular dev server on `0.0.0.0:4200` and proxies `/api` to the `backend` Compose service (`frontend/proxy.docker.json`), so the browser never needs CORS. The two `.dockerignore` files keep `node_modules`, `.git`, virtual environments, the PDFs and `ml-100k/` out of the build contexts. Train the artifacts (above) before building, because the image copies them rather than training.

```powershell
docker compose up --build
```

```powershell
docker compose ps
```

```powershell
docker compose down
```

Open <http://localhost:4200>. `.github/workflows/docker-build.yml` runs `docker compose build` on every push and pull request to `main`. A green run shows that both images build. It does not show that the model is accurate or that anything is deployed.

## Tests and builds

From the repository root:

```powershell
python -m pytest
```

From `frontend`:

```powershell
npm ci
npm run build
```

`tests/test_adaf.py` covers all five ADAF-Rec stages, sparse and edge cases, metrics, API validation, persistence and an end-to-end pipeline run (about 30 seconds). GitHub Actions runs the Python API tests and Angular production build on pushes and pull requests. On pushes to `main`, it also deploys the static Angular build to GitHub Pages. Enable Pages for the repository and select **GitHub Actions** as the build and deployment source. The Pages deployment does not package or expose the Python model/API.

## Original Streamlit application

The existing richer exploration app remains available from the repository root:

```powershell
streamlit run App.py
```

It provides existing-user and new-user recommendations, rating prediction, item-factor similarity, genre/year filters, and held-out evaluation charts.
