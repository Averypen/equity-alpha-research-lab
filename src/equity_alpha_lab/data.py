from __future__ import annotations

import numpy as np
import pandas as pd


def generate_ohlcv(tickers: list[str], start_date: str, end_date: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, end_date)
    frames = []

    for i, ticker in enumerate(tickers):
        drift = 0.00012 + i * 0.000015
        vol = 0.018 + i * 0.001
        returns = rng.normal(drift, vol, len(dates))
        close = 100.0 * np.exp(np.cumsum(returns))
        volume = rng.integers(200_000, 5_000_000, len(dates))
        frames.append(pd.DataFrame({"date": dates, "ticker": ticker, "close": close, "volume": volume}))

    return pd.concat(frames, ignore_index=True)
