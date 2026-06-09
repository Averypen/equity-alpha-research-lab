from __future__ import annotations

import pandas as pd


def build_weights(scores: pd.DataFrame, date: pd.Timestamp, max_positions: int, gross_exposure: float, max_weight_per_name: float) -> dict[str, float]:
    daily = scores[scores["date"] == date].dropna(subset=["score"]).sort_values("score", ascending=False).head(max_positions)
    if daily.empty:
        return {}
    weight = min(max_weight_per_name, gross_exposure / len(daily))
    return {str(row["ticker"]): weight for _, row in daily.iterrows()}


def run_backtest(prices: pd.DataFrame, scores: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    pivot = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    returns = pivot.pct_change().fillna(0.0)
    portfolio = config["portfolio"]
    costs = config["costs"]
    validation = config["validation"]

    dates = returns.loc[returns.index >= pd.Timestamp(validation["test_start_date"])].index
    rebalance_dates = set(pd.date_range(str(dates.min().date()), str(dates.max().date()), freq=portfolio["rebalance_frequency"]))

    equity = float(config["run"]["initial_capital"])
    current_weights: dict[str, float] = {}
    rows = []
    weight_rows = []

    cost_rate = (float(costs["commission_bps"]) + float(costs["slippage_bps"])) / 10000.0

    for date in dates:
        if date in rebalance_dates:
            target = build_weights(scores, date, int(portfolio["max_positions"]), float(portfolio["gross_exposure"]), float(portfolio["max_weight_per_name"]))
            names = set(current_weights) | set(target)
            turnover = sum(abs(target.get(name, 0.0) - current_weights.get(name, 0.0)) for name in names)
            equity *= 1.0 - turnover * cost_rate
            current_weights = target
            for ticker, weight in current_weights.items():
                weight_rows.append({"date": str(date.date()), "ticker": ticker, "weight": weight, "turnover": turnover})

        daily_return = sum(current_weights.get(ticker, 0.0) * float(returns.loc[date, ticker]) for ticker in current_weights if ticker in returns.columns)
        equity *= 1.0 + daily_return
        rows.append({"date": str(date.date()), "equity": equity, "daily_return": daily_return})

    return pd.DataFrame(rows), pd.DataFrame(weight_rows)
