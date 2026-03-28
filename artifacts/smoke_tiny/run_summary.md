# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.987133
- `linear_weighted_kappa`: 0.976663
- `macro_f1`: 0.954525
- `weighted_f1`: 0.973621
- `accuracy`: 0.974013
- `adjacent_accuracy`: 0.999500
- `urgent_recall`: 1.000000
- `urgent_precision`: 0.990499
- `undertriage_rate`: 0.013493
- `overtriage_rate`: 0.012494
- `mean_absolute_error`: 0.026487

## Thresholds
- `1.4526, 2.6570, 3.5131, 4.2585`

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
- `train_rows`: 2000
- `test_rows`: 500