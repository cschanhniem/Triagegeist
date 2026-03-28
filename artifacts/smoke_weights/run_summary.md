# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.992173
- `linear_weighted_kappa`: 0.985672
- `macro_f1`: 0.956492
- `weighted_f1`: 0.983367
- `accuracy`: 0.984000
- `adjacent_accuracy`: 0.999800
- `urgent_recall`: 0.998079
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.012200
- `overtriage_rate`: 0.003800
- `mean_absolute_error`: 0.016200

## Thresholds
- `1.8026, 2.6356, 3.4158, 4.2601`

## Artifacts
- `submission.csv`
- `oof_predictions.csv`
- `group_metrics.csv`
- `catboost_feature_importance.csv`
- `meta_coefficients.csv`
- `cv_metrics.json`
- `base_model_metrics.json`

## Smoke Configuration
- `train_rows`: 5000
- `test_rows`: 1000