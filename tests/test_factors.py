from equity_alpha_lab.data import generate_ohlcv
from equity_alpha_lab.factors import compute_factors


def test_factor_shape():
    ohlcv = generate_ohlcv(["AAA", "BBB"], "2020-01-01", "2020-06-30", 1)
    scores = compute_factors(ohlcv)
    assert list(scores.columns) == ["date", "ticker", "score"]
    assert len(scores) == len(ohlcv)
