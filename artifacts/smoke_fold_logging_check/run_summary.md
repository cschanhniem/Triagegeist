# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.953363
- `linear_weighted_kappa`: 0.920159
- `macro_f1`: 0.893138
- `weighted_f1`: 0.913511
- `accuracy`: 0.914894
- `adjacent_accuracy`: 0.996245
- `urgent_recall`: 0.933735
- `urgent_precision`: 0.993590
- `undertriage_rate`: 0.037547
- `overtriage_rate`: 0.047559
- `mean_absolute_error`: 0.088861

## Thresholds
- `1.5179, 2.8887, 3.3289, 3.7698`

## Complaint Overlap
- `train_unique_exact_complaints`: 4949
- `test_unique_exact_complaints`: 4412
- `test_unseen_exact_rows`: 39
- `test_unseen_exact_rate`: 0.00195
- `test_unseen_base_rows`: 9
- `test_unseen_base_rate`: 0.00045
- `train_deterministic_exact_row_coverage`: 0.9970375

## Artifacts
- `submission.csv`
- `oof_predictions.csv`
- `group_metrics.csv`
- `catboost_feature_importance.csv`
- `meta_coefficients.csv`
- `cv_metrics.json`
- `base_model_metrics.json`
- `complaint_overlap.json`

## Smoke Configuration
- `train_rows`: 800
- `test_rows`: 150