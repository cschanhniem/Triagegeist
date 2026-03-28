# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.999936
- `linear_weighted_kappa`: 0.999880
- `macro_f1`: 0.999576
- `weighted_f1`: 0.999862
- `accuracy`: 0.999862
- `adjacent_accuracy`: 1.000000
- `urgent_recall`: 1.000000
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.000125
- `overtriage_rate`: 0.000013
- `mean_absolute_error`: 0.000138

## Thresholds
- `1.5454, 2.9272, 3.4870, 4.1748`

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
- `oof_probabilities.npy`
- `test_probabilities.npy`
- `oof_predictions.csv`
- `group_metrics.csv`
- `catboost_feature_importance.csv`
- `meta_coefficients.csv`
- `cv_metrics.json`
- `base_model_metrics.json`
- `complaint_overlap.json`