"""Fit the serving ADAF-Rec artifact on all MovieLens ratings.

Uses the project's existing SVD artifact (models/movielens_svd) as the relevance
model, so the API's SVD and ADAF-Rec endpoints rank with identical predictions.
Weights come from reports/adaf/selected_config.json, which is written by the
validation experiments (`python -m api.adaf.experiments`); defaults are used if
that file is missing.

Run:  python -m api.train_adaf
"""

import json
import time

from api.adaf.data import load_movies
from api.adaf.pipeline import ARTIFACT_PATH, REPORT_DIR, ADAFConfig, ADAFModel
from api.model import ARTIFACT_PATH as SVD_PATH
from api.model import load_model, load_ratings, train_and_save_model


def main() -> None:
    t0 = time.time()
    if not SVD_PATH.is_file():
        train_and_save_model()
    svd, _ = load_model()
    cfg_path = REPORT_DIR / "selected_config.json"
    if cfg_path.is_file():
        values = json.loads(cfg_path.read_text())
        values["k_range"] = tuple(values["k_range"])
        config = ADAFConfig(**values)
        source = str(cfg_path.relative_to(REPORT_DIR.parents[1]))
    else:
        config, source = ADAFConfig(), "defaults (run python -m api.adaf.experiments to tune)"
    model = ADAFModel(config).fit(load_ratings(), load_movies(), svd_model=svd)
    model.save(ARTIFACT_PATH)
    print(f"Config: {source}; segments: {model.segmentation.k}; "
          f"opportunities: {int(model.gaps['is_opportunity'].sum())}; saved {ARTIFACT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
