"""Reproduce MatchMoment's grouped out-of-fold validation.

Reads the historical PetFinder tabular training CSV (not redistributed in
this repository; see `real-data/README.md`), refits all preprocessing inside
each fold, and reports pooled out-of-fold metrics. `RescuerID` defines the
groups only and is never a model feature, so no rescuer appears on both
sides of a fold. This is an internal robustness check on historical data,
not external validation and not a donation or fundraising metric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from model_utils import FEATURES, build_pipeline, prepare_features
from project_config import load_params


def pooled_oof_metrics(probabilities: np.ndarray, y: np.ndarray) -> dict:
    top_count = max(1, int(0.1 * len(probabilities)))
    top_indices = np.argsort(probabilities)[-top_count:]
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "top10_positive_rate": float(y[top_indices].mean()),
        "base_rate": float(y.mean()),
        "rows": int(len(y)),
    }


def evaluate(data_path: Path, params: dict) -> dict:
    frame = pd.read_csv(data_path)
    group_column = params["validation"]["group_column"]
    required = FEATURES + ["AdoptionSpeed", group_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("training CSV is missing columns: " + ", ".join(missing))

    y = (pd.to_numeric(frame["AdoptionSpeed"], errors="coerce") == 4).astype(int).to_numpy()
    groups = frame[group_column].to_numpy()
    features = prepare_features(frame)
    model_name = params["model"]["name"]
    splits = int(params["validation"]["group_kfold_splits"])

    protocols = {
        "stratified_kfold": StratifiedKFold(
            n_splits=splits,
            shuffle=True,
            random_state=int(params["validation"]["random_state"]),
        ).split(features, y),
        "group_kfold": GroupKFold(n_splits=splits).split(features, y, groups),
    }
    results: dict[str, dict] = {}
    for name, fold_indices in protocols.items():
        oof = np.zeros(len(y))
        for train_idx, test_idx in fold_indices:
            pipeline = build_pipeline(model_name, params)
            pipeline.fit(features.iloc[train_idx], y[train_idx])
            oof[test_idx] = pipeline.predict_proba(features.iloc[test_idx])[:, 1]
        results[name] = pooled_oof_metrics(oof, y)
    return {
        "model": model_name,
        "target": "AdoptionSpeed == 4 (not adopted within 100 days)",
        "group_column": group_column,
        "splits": splits,
        "groups": int(pd.Series(groups).nunique()),
        "protocols": results,
        "scope": (
            "Internal validation on the historical 2019 PetFinder tabular data. "
            "Not external validation, and not a donation, sponsor, or "
            "fundraising metric."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="real-data/train.csv")
    parser.add_argument("--params", default=None, help="Path to params.json")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = evaluate(Path(args.data), load_params(args.params))
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
