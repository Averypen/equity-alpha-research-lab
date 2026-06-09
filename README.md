# Equity Alpha Research Lab

Equity Alpha Research Lab is a synthetic-data public demonstration of a systematic equity research workflow.

It focuses on factor construction, cost-aware portfolio simulation, walk-forward validation, and research hygiene. It is not a production alpha disclosure.

## What This Repository Demonstrates

- Synthetic OHLCV data generation
- Momentum, volatility, and liquidity-style toy factors
- Composite score construction
- Walk-forward train/test slicing
- Cost-aware toy backtest
- Turnover and drawdown reporting
- Reproducible manifest

## What Is Intentionally Excluded

- Proprietary factor formulas
- Private stock universe logic
- Private parameters
- Live platform configuration
- Real trading logs
- Paid vendor data

## Quick Start

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/run_equity_alpha_demo.py --config configs/sample_config.yaml
```
