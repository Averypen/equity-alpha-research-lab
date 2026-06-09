# Machine Learning Research Workflow

This public demo adds a synthetic XGBoost research workflow to the equity research lab.

## Workflow

1. Generate synthetic OHLCV data.
2. Build point-in-time features.
3. Create forward-return labels with an explicit horizon.
4. Apply train/test split with an embargo gap.
5. Run a small XGBoost parameter sweep.
6. Write a leaderboard.
7. Export out-of-sample predictions.
8. Export feature importance.
9. Convert predictions into a simple top-ranked portfolio simulation.
10. Save a reproducible manifest.

## Public Boundary

The workflow demonstrates research process, not proprietary alpha. Features, labels, data, parameters, and results are synthetic.
