# ADAF-Rec: Audience-Demand-Aware Movie Recommendation — Multi-Technology DevOps Capstone

**Author:** Tayyab Ahmed Janjua (231736, BSSE-7B) · **Course:** DevOps Lab, BSSE Semester VII (Fall 2026)

[![Backend CI (PHP)](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/backend-ci.yml/badge.svg)](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/backend-ci.yml)
[![Frontend CI (Angular)](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/frontend-ci.yml)
[![Integration & E2E Gate](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/integration-e2e.yml/badge.svg)](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/integration-e2e.yml)
[![ML Service CI](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/ml-service-ci.yml/badge.svg)](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions/workflows/ml-service-ci.yml)

**Live deployment (AWS EC2):** http://3.26.171.187/ · API http://3.26.171.187:8080/api/health
**Manuscript (IEEE):** [paper/Journal_Manuscript.pdf](paper/Journal_Manuscript.pdf)

## Repository layout

```text
Movies-Dataset-Analysis/
├── backend-php/            # Mandatory PHP 8.3 API gateway (Composer, PHPStan, PHPUnit, Dockerfile, .dockerignore)
├── ml-service/             # Dockerfile + requirements for the Python/Flask ADAF-Rec inference microservice
├── api/                    # Python research code: SVD baseline, ADAF-Rec pipeline, Flask inference API
├── frontend/               # Angular 21 UI (Dockerfile, nginx.conf.template, .dockerignore, Vitest unit tests)
├── dataset/                # MovieLens 100K (u.data, movielens_100k.csv) + data dictionary & preprocessing notes
├── models/, reports/       # Trained artifacts (SVD, ADAF-Rec) and evaluation outputs
├── tests/                  # pytest suites for the ML service + tests/e2e/e2e.sh (full-stack E2E gate)
├── deploy/               # EC2 provisioning (CloudShell) + user-data bootstrap
├── docs/screenshots/     # CI, EC2, Security Group and live-UI evidence
├── ansible/                # inventory.ini + install_monitoring.yml (+ run_ansible.sh, ansible_output.log)
├── .github/workflows/
│   ├── backend-ci.yml      # Pipeline 1: PHP — composer install, php -l, PHPStan, PHPUnit, artifacts
│   ├── frontend-ci.yml     # Pipeline 2: Angular — npm ci, lint/tsc, unit tests, production build
│   ├── integration-e2e.yml # Pipeline 3: docker compose up + E2E gate -> deploy to EC2 (blocked on failure)
│   └── ml-service-ci.yml   # Python model/API tests (path-filtered)
├── paper/                  # Overleaf LaTeX (IEEEtran) source, refs.bib, figures + Journal_Manuscript.pdf
├── compose.yaml            # Single-command multi-container orchestration
├── .env.example            # Documented runtime configuration (no secrets)
└── README.md
```

Branching: `main` (deployable, protected by the E2E gate), `develop` (integration), `feature/*` (work branches).
The backend and frontend CI pipelines are **path-filtered** (`backend-php/**` vs `frontend/**`), so a PHP failure is reported only by Backend CI and never runs, passes or fails Frontend CI, and vice versa.

## 1. Research contribution & dataset

**Title.** *Loved by Some, Seen by Few: Audience-Demand-Aware Re-ranking for Surfacing Hidden Favourites in Movie Recommendation* (ADAF-Rec).

**Problem.** Matrix-factorisation recommenders (SVD) concentrate exposure on popular titles. Movies that a particular taste segment demonstrably likes but rarely sees in its top-10 lists (an *exposure gap*) are under-recommended, and naive popularity/fairness boosts tend to promote poorly supported items and hurt accuracy.

**Baseline paper.** Collaborative filtering models: an experimental and detailed comparative study, *Scientific Reports* (2025), [doi:10.1038/s41598-025-15096-4](https://doi.org/10.1038/s41598-025-15096-4). Background: *From Bias to Fairness: Mitigating Popularity Bias in LLM-Based Recommendation Systems via SFT and DPO* (motivation only; no LLM results are claimed here).

**Novel contribution.** A five-stage pipeline on top of SVD: user genre profiles → K-Means audience segments → empirical-Bayes Beta-Binomial segment demand with credible lower bounds → simulated exposure and demand–exposure gaps → confidence-gated re-ranking whose weights are tuned on validation only. Details below.

**Dataset.** MovieLens 100K — 100,000 ratings (1–5) from 943 users on 1,682 movies; see [dataset/README.md](dataset/README.md) for the data dictionary and preprocessing.

**Headline metrics (test, K = 10).** ADAF-Rec vs SVD: NDCG@10 0.0551 vs 0.0544, Recall@10 0.0381 vs 0.0375, catalogue coverage 17.2% vs 16.3%, high-demand-low-popularity slot share 10.2% vs 8.5%, demand–exposure Spearman ρ 0.51 vs 0.30. Rating prediction: SVD RMSE 0.986, MAE 0.781.

## 2. Multi-technology architecture

```text
            Browser
               │  http://<host>/            (port 80)
               ▼
 ┌───────────────────────────┐   /api/*   ┌──────────────────────────────┐   HTTP (Docker network)   ┌───────────────────────────┐
 │ frontend  (Angular 21 +   │ ─────────▶ │ backend-php  (PHP 8.3 +      │ ────────────────────────▶ │ ml-service (Python 3.12,  │
 │ nginx, static bundle)     │  reverse   │ Apache). Auth/sessions,      │   /api/catalog, /predict, │ Flask, Surprise SVD,      │
 │ container: movielens-     │  proxy     │ submissions (SQLite), CORS,  │   /recommendations,       │ ADAF-Rec artifact)        │
 │ frontend   :80            │            │ request orchestration :8080  │   /adaf/*                 │ internal only :5000       │
 └───────────────────────────┘            └──────────────────────────────┘                           └───────────────────────────┘
                                   all three on the user-defined bridge network `adafnet`
```

- **Angular → PHP.** The UI calls relative `/api/...` URLs. In Docker, nginx (`frontend/nginx.conf.template`) proxies `/api/` to `BACKEND_URL` (`http://backend-php:80`); in local dev, `proxy.conf.json` targets `127.0.0.1:8080`. The PHP API is also published on `:8080` with CORS headers (`CORS_ALLOWED_ORIGIN`) for direct cross-origin clients.
- **PHP-owned endpoints.** `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me` (bearer-token sessions, bcrypt passwords), `POST|GET /api/submissions` (PHP asks the ML service for a prediction and stores the result), `GET /api/health` (gateway + ML health).
- **PHP → Python.** Catalogue and research endpoints (`/api/catalog`, `/api/predict`, `/api/recommendations`, `/api/adaf/*`) are forwarded by PHP (`CurlMlClient`) to `ML_SERVICE_URL` (`http://ml-service:5000`). The ML service is not published on the host.

## 3. Local & Docker Compose guide

**Prerequisites:** Docker Engine 24+ with the Compose plugin (Docker Desktop on Windows/macOS).

```bash
git clone https://github.com/231736-Tayyab/Movies-Dataset-Analysis.git
cd Movies-Dataset-Analysis
cp .env.example .env          # edit ports / CORS origin / image tags if needed
docker compose up -d --build  # builds and starts ml-service, backend-php and frontend together
docker compose ps
```

Open http://localhost (UI) and http://localhost:8080/api/health (PHP API). Stop with `docker compose down` (add `-v` to delete the SQLite volume).

`docker compose ps` (local run):

```text
NAME                    IMAGE                                STATUS                    PORTS
movielens-backend-php   tayyab/movielens-backend-php:1.0.0   Up (healthy)              0.0.0.0:8080->80/tcp
movielens-frontend      tayyab/movielens-frontend:1.0.0      Up                        0.0.0.0:80->80/tcp
movielens-ml-service    tayyab/movielens-ml-service:1.0.0    Up (healthy)              5000/tcp
```

**Environment variables** (`.env`, documented in [.env.example](.env.example)): `APP_VERSION`, `IMAGE_NAMESPACE` (image tags), `FRONTEND_PORT`, `BACKEND_PORT`, `ML_SERVICE_URL`, `CORS_ALLOWED_ORIGIN`, `DB_PATH`, `BACKEND_URL`.

**Image tags.** Images are built as `${IMAGE_NAMESPACE}/movielens-<service>:${APP_VERSION}` (e.g. `tayyab/movielens-backend-php:1.0.0`); the integration pipeline additionally tags each as `:latest`. Manually:

```bash
for s in ml-service backend-php frontend; do docker tag tayyab/movielens-$s:1.0.0 tayyab/movielens-$s:latest; done
```

**Running tiers without Docker (development).**

```bash
# ML service (Python 3.12)
python -m venv .venv && . .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install numpy && pip install -r ml-service/requirements.txt
python -m api.train_model && python -m api.train_adaf   # only if models/ is missing
python -m api.app                                         # http://127.0.0.1:5000

# PHP gateway (PHP 8.2+, Composer)
cd backend-php && composer install
ML_SERVICE_URL=http://127.0.0.1:5000 php -S 127.0.0.1:8080 -t public

# Angular UI (Node 24)
cd frontend && npm ci && npm start                        # http://localhost:4200, proxies /api to :8080
```

**Tests.**

```bash
cd backend-php && composer install && vendor/bin/phpstan analyse && vendor/bin/phpunit   # 8 tests
cd frontend && npm ci && npm run lint && npm test -- --watch=false                        # 7 tests
python -m pytest tests -q                                                                 # 55 tests
docker compose up -d --build && bash tests/e2e/e2e.sh                                     # 22 E2E checks
```

## 4. Decoupled & combined CI/CD evidence

| Pipeline | File | Trigger | Stages |
| --- | --- | --- | --- |
| 1 · Backend CI | [.github/workflows/backend-ci.yml](.github/workflows/backend-ci.yml) | changes under `backend-php/**` | checkout → setup-php 8.3 → `composer validate` → `composer install` → `php -l` → PHPStan (level 6) → PHPUnit (JUnit XML) → upload tarball + JUnit artifacts |
| 2 · Frontend CI | [.github/workflows/frontend-ci.yml](.github/workflows/frontend-ci.yml) | changes under `frontend/**` | checkout → setup-node 24 → `npm ci` → `npm run lint` (tsc app + spec) → Vitest unit tests → `ng build` → upload `dist/` |
| 3 · Integration & E2E gate | [.github/workflows/integration-e2e.yml](.github/workflows/integration-e2e.yml) | push/PR to `main`/`develop` | `docker compose up -d --build --wait` → `docker compose ps` → `tests/e2e/e2e.sh` (22 assertions) → tag `:latest` → **deploy job `needs: e2e`** → SSH to EC2, `git reset --hard origin/main`, `docker compose up -d --build` → public smoke test |
| ML Service CI | [.github/workflows/ml-service-ci.yml](.github/workflows/ml-service-ci.yml) | changes under `api/**`, `dataset/**`, `models/**` | pytest (55 tests) |

The E2E suite covers: gateway/ML health, UI served and proxying, CORS preflight, registration (incl. duplicate and bad-password cases), login and session lookup, catalogue listing and item detail prediction, SVD and ADAF-Rec recommendations, the SVD/KNN/ADAF comparison, segments, evaluation metrics, invalid-input handling, and authenticated result submission + persistence. Any failed assertion exits non-zero, which fails the `e2e` job and skips `deploy`.

Green runs: see the [Actions tab](https://github.com/231736-Tayyab/Movies-Dataset-Analysis/actions) and the screenshots in [docs/screenshots/](docs/screenshots/).

## 5. AWS EC2 & Ansible proof-of-work

### AWS EC2 deployment (live)

| Item | Value |
| --- | --- |
| **Live UI** | **http://3.26.171.187/** (instance is stopped between demos; the public IP changes on each start — check the EC2 console) (DNS: http://ec2-3-26-171-187.ap-southeast-2.compute.amazonaws.com/) |
| **PHP API** | http://3.26.171.187:8080/api/health |
| Instance | `i-0db8737c4c0185179` (`adaf-rec-devops`), **t3.micro** (2 vCPU, 1 GiB RAM + 4 GiB swap), 20 GiB gp3 |
| OS / region | Ubuntu Server 24.04 LTS (amd64), Asia Pacific (Sydney) `ap-southeast-2b` |
| Runtime | Docker Engine 29.10.2, Docker Compose v5.8.1 |
| Access | SSH key pair `adaf-ec2` (ed25519, imported public key): `ssh -i ~/.ssh/adaf-ec2 ubuntu@3.26.171.187` |
| Security Group | `sg-067b14c00ae01a046` (`adaf-rec-sg`) |

Security Group inbound rules (everything else denied; the ML service port 5000 is **not** exposed):

| Type | Port | Source | Purpose |
| --- | --- | --- | --- |
| SSH | 22 | 0.0.0.0/0 | Administration / CI deploy |
| HTTP | 80 | 0.0.0.0/0 | Angular UI (nginx) |
| HTTPS | 443 | 0.0.0.0/0 | Reserved for TLS |
| Custom TCP | 8080 | 0.0.0.0/0 | PHP REST API |

Provisioning ([deploy/provision-ec2.sh](deploy/provision-ec2.sh), run in AWS CloudShell) imports the key, creates the Security Group and launches the instance with [deploy/ec2-user-data.sh](deploy/ec2-user-data.sh), which adds swap, installs Docker + Compose, clones this repo and runs `docker compose up -d --build`.

Deployment metrics (measured): cloud-init boot → stack healthy in **215 s**; public response times `GET /` 0.48 s, `GET :8080/api/health` 0.43 s, `GET /api/catalog` 1.12 s (from Pakistan to Sydney); memory in use with all three containers ≈ 534 MiB of 909 MiB. The full E2E suite run against the public IP passed **22/22**:

```bash
UI_URL=http://3.26.171.187 API_URL=http://3.26.171.187:8080 bash tests/e2e/e2e.sh
```

`docker compose ps` on EC2:

```text
NAME                    IMAGE                                STATUS          PORTS
movielens-backend-php   tayyab/movielens-backend-php:1.0.0   Up (healthy)    0.0.0.0:8080->80/tcp
movielens-frontend      tayyab/movielens-frontend:1.0.0      Up              0.0.0.0:80->80/tcp
movielens-ml-service    tayyab/movielens-ml-service:1.0.0    Up (healthy)    5000/tcp
```

**Continuous deployment.** `integration-e2e.yml`'s `deploy` job (runs only after `e2e` passes, on `main`) SSHes in and redeploys. It activates once the repository secrets `EC2_HOST` (`3.26.171.187`), `EC2_USER` (`ubuntu`) and `EC2_SSH_KEY` (private key) are set; without them the job is a no-op.

| Live UI on EC2 | EC2 instance | Security Group inbound rules |
| --- | --- | --- |
| ![Live UI](docs/screenshots/live-ec2-ui.png) | ![EC2 instance](docs/screenshots/ec2-instance.jpg) | ![Security group](docs/screenshots/security-group-inbound.jpg) |

GitHub Actions (all green): ![Actions](docs/screenshots/github-actions-green.jpg)

### Ansible

Control node: a throwaway `python:3.12-slim` container with `ansible-core 2.17` and the `community.docker` collection, mounted on the host Docker socket ([ansible/run_ansible.sh](ansible/run_ansible.sh)); the same script runs on the EC2 host.

- [ansible/inventory.ini](ansible/inventory.ini) targets the three running containers through the `community.docker.docker_api` connection plugin.
- [ansible/install_monitoring.yml](ansible/install_monitoring.yml) detects apt/apk, installs `net-tools` + `curl` only if missing, and verifies with `netstat -tln`. It uses `raw` because the Alpine nginx image has no Python.

```bash
docker compose up -d && bash ansible/run_ansible.sh
```

Output (local: [ansible_output.log](ansible/ansible_output.log); on EC2: [ansible_output_ec2.log](ansible/ansible_output_ec2.log)) — first run changes the two Debian containers, the second run changes nothing (idempotent):

```text
PLAY RECAP (run 1)
movielens-backend-php      : ok=4    changed=1    unreachable=0    failed=0
movielens-frontend         : ok=4    changed=0    unreachable=0    failed=0
movielens-ml-service       : ok=4    changed=1    unreachable=0    failed=0
PLAY RECAP (run 2)
movielens-backend-php      : ok=4    changed=0    unreachable=0    failed=0
movielens-frontend         : ok=4    changed=0    unreachable=0    failed=0
movielens-ml-service       : ok=4    changed=0    unreachable=0    failed=0
```

## 6. Research manuscript & citation

- Compiled PDF: [paper/Journal_Manuscript.pdf](paper/Journal_Manuscript.pdf) · LaTeX source: [paper/main.tex](paper/main.tex), [paper/refs.bib](paper/refs.bib), [paper/figures/](paper/figures/) (Overleaf export: [paper/ADAF_Rec_paper_overleaf.zip](paper/ADAF_Rec_paper_overleaf.zip)).
- Template: IEEE conference/journal template (`IEEEtran`), target venue *IEEE Access*.
- The manuscript includes a dedicated section **"System Architecture, DevOps Pipeline & Reproducibility"**.

```bibtex
@article{janjua2026adafrec,
  author  = {Tayyab Ahmed Janjua},
  title   = {Loved by Some, Seen by Few: Audience-Demand-Aware Re-ranking for Surfacing Hidden Favourites in Movie Recommendation},
  journal = {IEEE Access (submitted)},
  year    = {2026}
}
```

## ADAF-Rec: Audience-Demand-Aware Recommendation

ADAF-Rec extends the existing SVD recommender. It finds movies that a taste segment of users demonstrably likes but that SVD's top-10 lists rarely show to that segment. It then re-ranks SVD output using that evidence, with statistical confidence checks so that weakly supported movies are not promoted. SVD and user-KNN stay in the project as baselines.

### Pipeline

```text
dataset/u.data ratings (fitting split only)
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

### Train and evaluate ADAF-Rec

```bash
python -m api.train_adaf            # fits models/adaf_rec.joblib
python -m api.adaf.experiments      # validation tuning, test evaluation, charts -> reports/adaf/
```


## Original Streamlit application

The original exploratory Streamlit app is kept for reference: `pip install -r Requirements.txt && streamlit run App.py` (reads `dataset/u.data` and `dataset/movielens_100k.csv`).
