# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.957187
- `linear_weighted_kappa`: 0.929779
- `macro_f1`: 0.888451
- `weighted_f1`: 0.924798
- `accuracy`: 0.927000
- `adjacent_accuracy`: 0.995000
- `urgent_recall`: 0.937500
- `urgent_precision`: 0.989848
- `undertriage_rate`: 0.037000
- `overtriage_rate`: 0.036000
- `mean_absolute_error`: 0.078000

## Thresholds
- `1.5738, 2.7988, 3.3288, 4.0585`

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
- `train_rows`: 1000
- `test_rows`: 200