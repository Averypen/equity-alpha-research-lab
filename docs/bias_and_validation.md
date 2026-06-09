# Bias and Validation Controls

This repository demonstrates the following validation controls in public form:

## Look-Ahead Control

Features are computed from information available at or before the decision date. Labels are forward returns and are never included in the feature matrix.

## Embargo

The train/test split applies an embargo gap between the end of the training window and the start of the test window. This reduces leakage from overlapping labels and adjacent observations.

## Survivorship Bias

The synthetic universe is stable for demonstration. Production research should use point-in-time universe membership, delisting handling, corporate action adjustment, and data availability manifests.

## Cost Awareness

Toy portfolio simulations include explicit commission and slippage assumptions.

## Reproducibility

The run writes a config-driven manifest, leaderboard, predictions, feature importance, and portfolio results.
