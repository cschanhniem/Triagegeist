# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.998888
- `linear_weighted_kappa`: 0.998246
- `macro_f1`: 0.995755
- `weighted_f1`: 0.998197
- `accuracy`: 0.998200
- `adjacent_accuracy`: 0.999800
- `urgent_recall`: 0.998079
- `urgent_precision`: 1.000000
- `undertriage_rate`: 0.001000
- `overtriage_rate`: 0.000800
- `mean_absolute_error`: 0.002000

## Thresholds
- `1.5520, 2.6973, 3.4385, 4.2297`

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
- `train_rows`: 5000
- `test_rows`: 1000