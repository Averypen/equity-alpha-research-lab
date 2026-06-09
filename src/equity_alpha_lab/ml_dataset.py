from __future__ import annotations

import pandas as pd


def build_ml_dataset(ohlcv: pd.DataFrame, label_horizon_days: int, label_threshold: float) -> pd.DataFrame:
    data = ohlcv.sort_values(["ticker", "date"]).copy()
    grouped = data.groupby("ticker", group_keys=False)

    returns = grouped["close"].pct_change()
    data["momentum_21"] = grouped["close"].pct_change(21)
    data["momentum_63"] = grouped["close"].pct_change(63)
    data["volatility_21"] = returns.rolling(21).std().reset_index(level=0, drop=True)
    data["reversal_5"] = -grouped["close"].pct_change(5)
    data["liquidity_proxy"] = grouped["volume"].rolling(21).mean().reset_index(level=0, drop=True)
    data["liquidity_rank"] = data.groupby("date")["liquidity_proxy"].rank(pct=True)

    future_return = grouped["close"].shift(-label_horizon_days) / data["close"] - 1.0
    data["forward_return"] = future_return
    data["label"] = (future_return > label_threshold).astype(int)

    return data.dropna(subset=["forward_return"]).reset_index(drop=True)


def split_with_embargo(dataset: pd.DataFrame, validation_config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_start = pd.Timestamp(validation_config["train_start_date"])
    train_end = pd.Timestamp(validation_config["train_end_date"])
    embargo_days = int(validation_config["embargo_days"])
    test_start = pd.Timestamp(validation_config["test_start_date"])
    test_end = pd.Timestamp(validation_config["test_end_date"])

    min_allowed_test_start = train_end + pd.Timedelta(days=embargo_days)
    effective_test_start = max(test_start, min_allowed_test_start)

    train = dataset[(dataset["date"] >= train_start) & (dataset["date"] <= train_end)].copy()
    test = dataset[(dataset["date"] >= effective_test_start) & (dataset["date"] <= test_end)].copy()

    return train.reset_index(drop=True), test.reset_index(drop=True)
