# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.967775
- `linear_weighted_kappa`: 0.939297
- `macro_f1`: 0.906690
- `weighted_f1`: 0.930480
- `accuracy`: 0.931000
- `adjacent_accuracy`: 1.000000
- `urgent_recall`: 0.985577
- `urgent_precision`: 0.976190
- `undertriage_rate`: 0.039000
- `overtriage_rate`: 0.030000
- `mean_absolute_error`: 0.069000

## Thresholds
- `1.6494, 2.6229, 3.2993, 4.1691`

## Artifacts
- `submission.csv`
- `oof_predictions.csv`
- `group_metrics.csv`
- `catboost_feature_importance.csv`
- `meta_coefficients.csv`
- `cv_metrics.json`
- `base_model_metrics.json`

## Smoke Configuration
- `train_rows`: 1000
- `test_rows`: 200