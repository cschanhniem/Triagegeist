# Blended Triagegeist Run

## Input Runs
- `full_local_v8d_exported_2fold` from `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v8d_exported_2fold`
- `full_local_v8d_exported_2fold_seed7` from `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v8d_exported_2fold_seed7`

## Weights
- `full_local_v8d_exported_2fold`: `1.000`
- `full_local_v8d_exported_2fold_seed7`: `0.000`

## Prediction Strategy
- `thresholds`

## CV Metrics
- `quadratic_weighted_kappa`: 0.999971
- `linear_weighted_kappa`: 0.999945
- `macro_f1`: 0.999808
- `weighted_f1`: 0.999938
- `accuracy`: 0.999938
- `adjacent_accuracy`: 1.000000
- `urgent_recall`: 1.000000
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.000025
- `overtriage_rate`: 0.000037
- `mean_absolute_error`: 0.000063

## Thresholds
- `1.5750, 2.5000, 3.5000, 4.5000`

## Artifacts
- `submission.csv`
- `oof_predictions.csv`
- `oof_probabilities.npy`
- `test_probabilities.npy`
- `blend_weights.csv`
- `blend_strategy.csv`
- `cv_metrics.json`
- `thresholds.json`