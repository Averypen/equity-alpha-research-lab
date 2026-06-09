import yaml

from equity_alpha_lab.backtest import run_backtest
from equity_alpha_lab.data import generate_ohlcv
from equity_alpha_lab.factors import compute_factors


def test_backtest_outputs_rows():
    config = yaml.safe_load(open("configs/sample_config.yaml", encoding="utf-8"))
    ohlcv = generate_ohlcv(config["universe"]["tickers"], config["run"]["start_date"], config["run"]["end_date"], int(config["run"]["seed"]))
    scores = compute_factors(ohlcv)
    daily, weights = run_backtest(ohlcv, scores, config)
    assert not daily.empty
    assert "equity" in daily.columns
    assert not weights.empty
