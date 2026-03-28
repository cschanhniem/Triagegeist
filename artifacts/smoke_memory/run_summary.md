# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.991380
- `linear_weighted_kappa`: 0.984577
- `macro_f1`: 0.946378
- `weighted_f1`: 0.981930
- `accuracy`: 0.983000
- `adjacent_accuracy`: 0.999600
- `urgent_recall`: 0.998079
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.013400
- `overtriage_rate`: 0.003600
- `mean_absolute_error`: 0.017400

## Thresholds
- `1.6630, 2.8134, 3.4551, 4.1301`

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