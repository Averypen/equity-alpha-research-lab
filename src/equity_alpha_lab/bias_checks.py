from __future__ import annotations

import pandas as pd


def assert_no_feature_label_overlap(feature_columns: list[str]) -> None:
    forbidden = {"label", "forward_return", "future_return"}
    overlap = forbidden.intersection(set(feature_columns))
    if overlap:
        raise ValueError(f"Feature set contains label/leakage columns: {sorted(overlap)}")


def validate_embargo(train: pd.DataFrame, test: pd.DataFrame, embargo_days: int) -> dict[str, object]:
    if train.empty or test.empty:
        raise ValueError("Train and test datasets must be non-empty.")

    train_end = pd.Timestamp(train["date"].max())
    test_start = pd.Timestamp(test["date"].min())
    gap_days = int((test_start - train_end).days)
    passed = gap_days >= embargo_days

    return {
        "train_end": str(train_end.date()),
        "test_start": str(test_start.date()),
        "gap_days": gap_days,
        "required_embargo_days": int(embargo_days),
        "passed": bool(passed),
    }


def point_in_time_feature_audit(dataset: pd.DataFrame, feature_columns: list[str]) -> dict[str, object]:
    assert_no_feature_label_overlap(feature_columns)
    missing = [col for col in feature_columns if col not in dataset.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    null_rates = {col: float(dataset[col].isna().mean()) for col in feature_columns}
    return {
        "feature_columns": feature_columns,
        "missing_features": missing,
        "null_rates": null_rates,
        "passed": True,
    }


def survivorship_bias_note(tickers: list[str]) -> dict[str, object]:
    return {
        "public_demo_universe_size": len(tickers),
        "synthetic_static_universe": True,
        "production_requirement": "Use point-in-time universe membership, delisting records, and data-availability manifests.",
    }
