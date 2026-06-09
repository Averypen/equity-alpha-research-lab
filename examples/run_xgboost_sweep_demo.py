from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from equity_alpha_lab.bias_checks import point_in_time_feature_audit, survivorship_bias_note, validate_embargo
from equity_alpha_lab.data import generate_ohlcv
from equity_alpha_lab.ml_dataset import build_ml_dataset, split_with_embargo
from equity_alpha_lab.ml_portfolio import run_prediction_portfolio
from equity_alpha_lab.reporting import summarize, write_json
from equity_alpha_lab.xgb_sweep import run_xgboost_sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    run_id = f"{config['run']['run_id_prefix']}_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = config["features"]["feature_columns"]

    ohlcv = generate_ohlcv(
        config["universe"]["tickers"],
        config["run"]["start_date"],
        config["run"]["end_date"],
        int(config["run"]["seed"]),
    )
    dataset = build_ml_dataset(
        ohlcv,
        label_horizon_days=int(config["features"]["label_horizon_days"]),
        label_threshold=float(config["features"]["label_threshold"]),
    )
    train, test = split_with_embargo(dataset, config["validation"])

    feature_audit = point_in_time_feature_audit(dataset, feature_columns)
    embargo_audit = validate_embargo(train, test, int(config["validation"]["embargo_days"]))
    survivorship_note = survivorship_bias_note(config["universe"]["tickers"])

    leaderboard, predictions, importance = run_xgboost_sweep(
        train=train,
        test=test,
        feature_columns=feature_columns,
        param_grid=config["sweep"]["param_grid"],
        seed=int(config["run"]["seed"]),
    )

    best_model_id = str(leaderboard.iloc[0]["model_id"])
    daily, weights = run_prediction_portfolio(predictions, config, best_model_id)
    summary = summarize(daily)

    dataset.to_csv(run_dir / "ml_dataset.csv", index=False)
    leaderboard.to_csv(run_dir / "xgb_leaderboard.csv", index=False)
    predictions.to_csv(run_dir / "oos_predictions.csv", index=False)
    importance.to_csv(run_dir / "feature_importance.csv", index=False)
    daily.to_csv(run_dir / "prediction_portfolio.csv", index=False)
    weights.to_csv(run_dir / "prediction_weights.csv", index=False)

    manifest = {
        "run_id": run_id,
        "config_path": str(config_path),
        "synthetic_data": True,
        "xgboost_sweep": True,
        "private_alpha_excluded": True,
        "best_model_id": best_model_id,
        "feature_audit": feature_audit,
        "embargo_audit": embargo_audit,
        "survivorship_note": survivorship_note,
        "summary": summary,
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "performance_summary.json", summary)

    print("RUN_OK")
    print(f"run_id={run_id}")
    print(f"run_dir={run_dir}")
    print({"best_model_id": best_model_id, "summary": summary, "embargo_audit": embargo_audit})


if __name__ == "__main__":
    main()
