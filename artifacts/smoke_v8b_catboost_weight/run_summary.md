# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.999352
- `linear_weighted_kappa`: 0.998773
- `macro_f1`: 0.997647
- `weighted_f1`: 0.998599
- `accuracy`: 0.998600
- `adjacent_accuracy`: 1.000000
- `urgent_recall`: 1.000000
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.000400
- `overtriage_rate`: 0.001000
- `mean_absolute_error`: 0.001400

## Thresholds
- `1.5879, 2.8216, 3.3014, 3.9951`

## Complaint Overlap
- `train_unique_exact_complaints`: 4949
- `test_unique_exact_complaints`: 4412
- `test_unseen_exact_rows`: 39
- `test_unseen_exact_rate`: 0.00195
- `test_unseen_base_rows`: 9
- `test_unseen_base_rate`: 0.00045
- `test_unseen_family_rows`: 0
- `test_unseen_family_rate`: 0.0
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
- `train_rows`: 5000
- `test_rows`: 1000