# Dataset: MovieLens 100K

Source: GroupLens Research, *MovieLens 100K* (F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS 5(4), 2015). 100,000 ratings, 943 users, 1,682 movies, collected 1997–1998. Small enough (~3 MB) to be committed in full.

## Files and data dictionary

### `u.data` (tab-separated, no header)

| Column | Type | Description |
| --- | --- | --- |
| `user_id` | int (1–943) | Anonymised MovieLens user |
| `movie_id` | int (1–1682) | MovieLens item id (joins to `movielens_100k.csv`) |
| `rating` | int (1–5) | Explicit star rating |
| `timestamp` | int | Unix seconds; used for the per-user temporal split |

### `movielens_100k.csv` (comma-separated, header row)

| Column | Type | Description |
| --- | --- | --- |
| `movie_id` | int | Item id |
| `title` | str | Title (title-cased by the API) |
| `year` | int / null | Release year parsed from the release date |
| `genres` | str | Space-separated genre names (19 MovieLens genres) |
| other columns | — | Original item metadata and one-hot genre flags |

## Preprocessing (code: `api/model.py`, `api/adaf/data.py`)

1. Load `u.data` with pandas, keep the original ids and the 1–5 scale.
2. Join item metadata; fill missing titles/genres with empty strings; title-case titles.
3. Positive feedback = rating ≥ 4 (the "like" threshold).
4. ADAF-Rec experiments: per-user temporal split — oldest 70% train, next 10% validation, latest 20% test — with leakage checks (no shared user–item pairs; no fitting rating later than a held-out rating).
5. Genres attached to fewer than 30 movies are dropped from user profiles.

The trained serving artifacts derived from this data live in `models/`; evaluation outputs in `reports/adaf/`.
