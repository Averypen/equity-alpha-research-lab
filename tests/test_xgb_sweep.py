import yaml

from equity_alpha_lab.data import generate_ohlcv
from equity_alpha_lab.ml_dataset import build_ml_dataset, split_with_embargo
from equity_alpha_lab.xgb_sweep import expand_param_grid, run_xgboost_sweep


def test_expand_param_grid():
    grid = {"a": [1, 2], "b": [3]}
    expanded = expand_param_grid(grid)
    assert len(expanded) == 2


def test_xgboost_sweep_outputs():
    config = yaml.safe_load(open("configs/xgboost_sweep_config.yaml", encoding="utf-8"))
    ohlcv = generate_ohlcv(config["universe"]["tickers"], config["run"]["start_date"], config["run"]["end_date"], int(config["run"]["seed"]))
    dataset = build_ml_dataset(ohlcv, int(config["features"]["label_horizon_days"]), float(config["features"]["label_threshold"]))
    train, test = split_with_embargo(dataset, config["validation"])
    leaderboard, predictions, importance = run_xgboost_sweep(
        train,
        test,
        config["features"]["feature_columns"],
        {"max_depth": [2], "learning_rate": [0.05], "n_estimators": [5], "subsample": [0.8], "colsample_bytree": [0.8]},
        seed=1,
    )
    assert not leaderboard.empty
    assert not predictions.empty
    assert not importance.empty
