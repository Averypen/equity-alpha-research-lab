from __future__ import annotations

import pandas as pd


def run_prediction_portfolio(predictions: pd.DataFrame, config: dict, model_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_predictions = predictions[predictions["model_id"] == model_id].copy()
    portfolio = config["portfolio"]
    costs = config["costs"]

    dates = sorted(pd.to_datetime(selected_predictions["date"]).unique())
    rebalance_dates = set(pd.date_range(str(pd.Timestamp(dates[0]).date()), str(pd.Timestamp(dates[-1]).date()), freq=portfolio["rebalance_frequency"]))

    equity = float(config["run"]["initial_capital"])
    current_weights: dict[str, float] = {}
    daily_rows = []
    weight_rows = []
    cost_rate = (float(costs["commission_bps"]) + float(costs["slippage_bps"])) / 10000.0

    for raw_date in dates:
        date = pd.Timestamp(raw_date)
        daily = selected_predictions[selected_predictions["date"] == date]
        if date in rebalance_dates:
            ranked = daily.sort_values("prediction", ascending=False).head(int(portfolio["max_positions"]))
            weight = min(float(portfolio["max_weight_per_name"]), float(portfolio["gross_exposure"]) / max(1, len(ranked)))
            target = {str(row["ticker"]): weight for _, row in ranked.iterrows()}
            names = set(current_weights) | set(target)
            turnover = sum(abs(target.get(name, 0.0) - current_weights.get(name, 0.0)) for name in names)
            equity *= 1.0 - turnover * cost_rate
            current_weights = target
            for ticker, ticker_weight in current_weights.items():
                weight_rows.append({"date": str(date.date()), "ticker": ticker, "weight": ticker_weight, "turnover": turnover})

        # This public demo uses label horizon returns at decision rows as a simplified evaluation proxy.
        return_map = {str(row["ticker"]): float(row["forward_return"]) / 21.0 for _, row in daily.iterrows()}
        daily_return = sum(current_weights.get(ticker, 0.0) * return_map.get(ticker, 0.0) for ticker in current_weights)
        equity *= 1.0 + daily_return
        daily_rows.append({"date": str(date.date()), "equity": equity, "daily_return": daily_return})

    return pd.DataFrame(daily_rows), pd.DataFrame(weight_rows)
