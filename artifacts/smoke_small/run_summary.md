# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.998246
- `linear_weighted_kappa`: 0.996674
- `macro_f1`: 0.989651
- `weighted_f1`: 0.996223
- `accuracy`: 0.996200
- `adjacent_accuracy`: 1.000000
- `urgent_recall`: 1.000000
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.000800
- `overtriage_rate`: 0.003000
- `mean_absolute_error`: 0.003800

## Thresholds
- `1.5939, 2.4989, 3.5494, 4.0697`

## Artifacts
- `submission.csv`
- `oof_predictions.csv`
- `group_metrics.csv`
- `catboost_feature_importance.csv`
- `lightgbm_feature_importance.csv`
- `meta_coefficients.csv`
- `cv_metrics.json`
- `base_model_metrics.json`

## Smoke Configuration
- `train_rows`: 5000
- `test_rows`: 1000