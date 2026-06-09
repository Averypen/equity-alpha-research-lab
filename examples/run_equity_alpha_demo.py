from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from equity_alpha_lab.backtest import run_backtest
from equity_alpha_lab.data import generate_ohlcv
from equity_alpha_lab.factors import compute_factors
from equity_alpha_lab.reporting import summarize, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    run_id = f"{config['run']['run_id_prefix']}_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    ohlcv = generate_ohlcv(config["universe"]["tickers"], config["run"]["start_date"], config["run"]["end_date"], int(config["run"]["seed"]))
    scores = compute_factors(ohlcv)
    daily, weights = run_backtest(ohlcv, scores, config)
    summary = summarize(daily)

    daily.to_csv(run_dir / "daily_portfolio.csv", index=False)
    weights.to_csv(run_dir / "weights.csv", index=False)
    write_json(run_dir / "performance_summary.json", summary)
    write_json(run_dir / "manifest.json", {"run_id": run_id, "synthetic_data": True, "private_alpha_excluded": True, "summary": summary})

    print("RUN_OK")
    print(f"run_id={run_id}")
    print(f"run_dir={run_dir}")
    print(summary)


if __name__ == "__main__":
    main()
