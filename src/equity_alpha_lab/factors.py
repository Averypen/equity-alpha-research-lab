from __future__ import annotations

import pandas as pd


def compute_factors(ohlcv: pd.DataFrame) -> pd.DataFrame:
    data = ohlcv.sort_values(["ticker", "date"]).copy()
    grouped = data.groupby("ticker", group_keys=False)
    returns = grouped["close"].pct_change()

    data["momentum_63"] = grouped["close"].pct_change(63)
    data["momentum_21"] = grouped["close"].pct_change(21)
    data["volatility_21"] = returns.rolling(21).std().reset_index(level=0, drop=True)
    data["liquidity_proxy"] = grouped["volume"].rolling(21).mean().reset_index(level=0, drop=True)

    liquidity_rank = data.groupby("date")["liquidity_proxy"].rank(pct=True)
    data["score"] = (
        data["momentum_63"].fillna(0.0) * 0.50
        + data["momentum_21"].fillna(0.0) * 0.30
        - data["volatility_21"].fillna(data["volatility_21"].median()) * 0.40
        + liquidity_rank.fillna(0.5) * 0.05
    )

    return data[["date", "ticker", "score"]]
