"""Train, evaluate, and export MatchMoment's real-data Adoption-risk model.

Expected external historical data (not the AI Fur Good starter dataset):
    real-data/train.csv (PetFinder Adoption Prediction, 2019)
Optional Pawpularity evaluation file:
    real-data/pawpularity-train.csv

Target: AdoptionSpeed == 4, interpreted by the project as not adopted within
100 days. The validation split is stratified and held out; the exported
production pipeline is then refit on all 14,993 available adoption rows.
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model_utils import FEATURES, FEATURE_RANGES, build_pipeline, prepare_features


def evaluate_adoption(data_path: Path, deploy_model: str, output_path: Path) -> dict:
    df = pd.read_csv(data_path)
    required = FEATURES + ["AdoptionSpeed"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("train.csv is missing columns: " + ", ".join(missing))
    if len(df) < 20:
        raise ValueError("The adoption dataset is too small for a held-out evaluation.")

    y = (pd.to_numeric(df["AdoptionSpeed"], errors="coerce") == 4).astype(int)
    if y.nunique() != 2:
        raise ValueError("AdoptionSpeed must contain both urgent (4) and non-urgent classes.")

    X = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(
        f"Adoption rows={len(df)} urgent_rate={y.mean():.3f} "
        f"train={len(X_train)} test={len(X_test)} test_rate={y_test.mean():.3f}"
    )

    results: dict[str, dict] = {}
    for name, model in [
        ("dummy_prior", DummyClassifier(strategy="prior")),
        ("logistic", build_pipeline("logistic")),
        ("hist_gb", build_pipeline("hist_gb")),
    ]:
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        top_count = max(1, int(0.1 * len(probabilities)))
        top_indices = np.argsort(probabilities)[-top_count:]
        metrics = {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
            "top10_urgent_rate": float(y_test.iloc[top_indices].mean()),
            "base_rate": float(y_test.mean()),
            "validation_rows": int(len(y_test)),
        }
        results[name] = metrics
        print(
            f"{name}: AUC={metrics['roc_auc']:.3f} "
            f"AP={metrics['average_precision']:.3f} "
            f"Brier={metrics['brier_score']:.3f} "
            f"top10pct_urgent_rate={metrics['top10_urgent_rate']:.3f}"
        )

    if deploy_model not in ("logistic", "hist_gb"):
        raise ValueError("--deploy-model must be logistic or hist_gb.")

    # Refit the selected, evaluated pipeline on all available adoption records.
    final_pipeline = build_pipeline(deploy_model)
    final_pipeline.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_validation = results[deploy_model]
    bundle = {
        "artifact_version": 3,
        "pipeline": final_pipeline,
        "model_name": deploy_model,
        "features": FEATURES,
        "feature_ranges": FEATURE_RANGES,
        "training_rows": int(len(df)),
        "target": "AdoptionSpeed == 4 (not adopted within 100 days)",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "validation_protocol": "stratified random 80/20 holdout; random_state=42",
        "validation": selected_validation,
        "all_candidate_metrics": results,
        "dataset_file": data_path.name,
        "data_source": "Legacy PetFinder Adoption Prediction Kaggle competition dataset (2019); historical external data, not the AI Fur Good starter dataset.",
        "source_competition": "PetFinder Adoption Prediction (2019)",
        "source_competition_url": "https://www.kaggle.com/competitions/petfinder-adoption-prediction",
        "data_scope_note": "Validation is internal to this historical dataset. It is not external validation on current shelters, modern adoption inventory, Tunisian shelters, donor behaviour, or fundraising outcomes.",
        "target_scope_note": "The model estimates the historical label AdoptionSpeed == 4 (project interpretation: not adopted within 100 days). It does not predict donations, medical urgency, or intervention effects.",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    joblib.dump(bundle, output_path)

    metrics_path = output_path.with_name("adoption_model_metrics.json")
    public_metrics = {key: value for key, value in bundle.items() if key != "pipeline"}
    metrics_path.write_text(json.dumps(public_metrics, indent=2), encoding="utf-8")

    print(f"\nSaved deployable model: {output_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Deployed model: {deploy_model}")
    return bundle


def evaluate_pawpularity(data_path: Path) -> None:
    pw = pd.read_csv(data_path)
    flags = [column for column in pw.columns if column not in ("Id", "Pawpularity")]
    X, y = pw[flags], pd.to_numeric(pw["Pawpularity"], errors="coerce")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(
        f"\nPawpularity rows={len(pw)} mean={y.mean():.1f} std={y.std():.1f} "
        f"train={len(X_train)} test={len(X_test)}"
    )
    for name, model in [
        ("dummy_mean", DummyRegressor(strategy="mean")),
        ("ridge", Ridge()),
        ("hist_gb", HistGradientBoostingRegressor(random_state=42)),
    ]:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        print(
            f"{name}: RMSE={rmse:.2f} "
            f"MAE={mean_absolute_error(y_test, predictions):.2f} "
            f"R2={r2_score(y_test, predictions):.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MatchMoment adoption-risk model.")
    parser.add_argument("--data-dir", default="real-data", help="Folder containing train.csv")
    parser.add_argument(
        "--deploy-model", choices=["logistic", "hist_gb"], default="hist_gb",
        help="Which evaluated classifier to export for app inference.",
    )
    parser.add_argument(
        "--output", default="models/adoption_model.joblib",
        help="Path for the deployable model artifact.",
    )
    parser.add_argument(
        "--skip-pawpularity", action="store_true",
        help="Skip the optional Pawpularity regression comparison.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    evaluate_adoption(data_dir / "train.csv", args.deploy_model, Path(args.output))
    pawpularity_path = data_dir / "pawpularity-train.csv"
    if not args.skip_pawpularity and pawpularity_path.exists():
        evaluate_pawpularity(pawpularity_path)
    elif not args.skip_pawpularity:
        print("\nPawpularity file not found; skipped its optional regression evaluation.")


if __name__ == "__main__":
    main()
