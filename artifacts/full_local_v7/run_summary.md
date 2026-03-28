# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.999954
- `linear_weighted_kappa`: 0.999912
- `macro_f1`: 0.999692
- `weighted_f1`: 0.999900
- `accuracy`: 0.999900
- `adjacent_accuracy`: 1.000000
- `urgent_recall`: 1.000000
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.000037
- `overtriage_rate`: 0.000063
- `mean_absolute_error`: 0.000100

## Thresholds
- `1.5125, 2.4883, 3.5991, 4.4014`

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