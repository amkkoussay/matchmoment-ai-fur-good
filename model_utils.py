"""Shared preprocessing and pipeline definitions for MatchMoment's adoption model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_config import load_params

FEATURES = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
]

CATEGORICAL = [
    "Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "State",
]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]

# Observed feature ranges in the historical training file. The live demo rejects
# out-of-range values instead of silently extrapolating beyond this model's domain.
FEATURE_RANGES = {
    "Type": (1, 2), "Age": (0, 255), "Breed1": (0, 307), "Breed2": (0, 307),
    "Gender": (1, 3), "Color1": (1, 7), "Color2": (0, 7), "Color3": (0, 7),
    "MaturitySize": (1, 4), "FurLength": (1, 3), "Vaccinated": (1, 3),
    "Dewormed": (1, 3), "Sterilized": (1, 3), "Health": (1, 3),
    "Quantity": (1, 20), "Fee": (0, 3000), "State": (41324, 41415),
    "VideoAmt": (0, 8), "PhotoAmt": (0, 30),
}


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature selection and transformations at train and inference time."""
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError("Missing model feature columns: " + ", ".join(missing))

    data = frame[FEATURES].copy()
    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["Age"] = np.log1p(data["Age"].clip(lower=0))
    data["Fee"] = np.log1p(data["Fee"].clip(lower=0))
    return data


def build_pipeline(model_name: str = "logistic", params: dict | None = None) -> Pipeline:
    """Build one of the two evaluated classifiers from `params.json`."""
    model_params = (params or load_params())["model"]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=int(model_params["one_hot_min_frequency"]),
                ),
                CATEGORICAL,
            ),
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC,
            ),
        ],
        sparse_threshold=0,
    )

    if model_name == "logistic":
        # The supplied script used alpha=10, which LogisticRegression does not accept.
        # C is inverse regularization strength, so C=0.1 is the corresponding setting.
        logistic = model_params["logistic"]
        estimator = LogisticRegression(
            max_iter=int(logistic["max_iter"]), C=float(logistic["C"])
        )
    elif model_name == "hist_gb":
        hist_gb = model_params["hist_gradient_boosting"]
        estimator = HistGradientBoostingClassifier(
            random_state=int(model_params["random_state"]),
            learning_rate=float(hist_gb["learning_rate"]),
            max_leaf_nodes=int(hist_gb["max_leaf_nodes"]),
            min_samples_leaf=int(hist_gb["min_samples_leaf"]),
            l2_regularization=float(hist_gb["l2_regularization"]),
        )
    else:
        raise ValueError("model_name must be 'logistic' or 'hist_gb'.")

    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
