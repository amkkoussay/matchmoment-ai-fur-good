"""Load and validate MatchMoment's checked-in run parameters.

`params.json` is the single source for model hyperparameters, validation
settings, and the transparent allocation weights, so a run can be reproduced
and reviewed without hunting constants through the code. Environment
variables still own deployment secrets and paths; they never live here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PARAMS_PATH = BASE_DIR / "params.json"


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    params_path = Path(path or os.environ.get("MATCHMOMENT_PARAMS", DEFAULT_PARAMS_PATH))
    with params_path.open(encoding="utf-8") as handle:
        params = json.load(handle)
    validate_params(params)
    return params


def validate_params(params: dict[str, Any]) -> None:
    weights = params["allocation_weights"]
    total = sum(float(value) for value in weights.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"allocation_weights must sum to 1.0, got {total}")
    if any(float(value) < 0 for value in weights.values()):
        raise ValueError("allocation_weights must be non-negative")
    if params["model"]["name"] not in ("hist_gb", "logistic"):
        raise ValueError("model.name must be 'hist_gb' or 'logistic'")
    splits = int(params["validation"]["group_kfold_splits"])
    if splits < 2:
        raise ValueError("validation.group_kfold_splits must be at least 2")
