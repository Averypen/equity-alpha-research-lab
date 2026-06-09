from __future__ import annotations

from itertools import product
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier


def expand_param_grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(param_grid.keys())
    values = [param_grid[key] for key in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def run_xgboost_sweep(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    param_grid: dict[str, list[Any]],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x_train = train[feature_columns].fillna(0.0)
    y_train = train["label"].astype(int)
    x_test = test[feature_columns].fillna(0.0)
    y_test = test["label"].astype(int)

    leaderboard_rows = []
    prediction_frames = []
    importance_frames = []

    for index, params in enumerate(expand_param_grid(param_grid)):
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            tree_method="hist",
            n_jobs=1,
            **params,
        )
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predicted = (probabilities >= 0.5).astype(int)

        try:
            auc = float(roc_auc_score(y_test, probabilities))
        except ValueError:
            auc = float("nan")

        accuracy = float(accuracy_score(y_test, predicted))
        model_id = f"xgb_{index:03d}"

        leaderboard_rows.append({"model_id": model_id, "auc": auc, "accuracy": accuracy, **params})

        pred = test[["date", "ticker", "forward_return", "label"]].copy()
        pred["model_id"] = model_id
        pred["prediction"] = probabilities
        prediction_frames.append(pred)

        importance_frames.append(
            pd.DataFrame(
                {
                    "model_id": model_id,
                    "feature": feature_columns,
                    "importance": model.feature_importances_,
                }
            )
        )

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(["auc", "accuracy"], ascending=False).reset_index(drop=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    importance = pd.concat(importance_frames, ignore_index=True)

    return leaderboard, predictions, importance
