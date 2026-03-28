# Triagegeist Run Summary

## CV Metrics
- `quadratic_weighted_kappa`: 0.957104
- `linear_weighted_kappa`: 0.929697
- `macro_f1`: 0.888633
- `weighted_f1`: 0.924851
- `accuracy`: 0.927000
- `adjacent_accuracy`: 0.995000
- `urgent_recall`: 0.932692
- `urgent_precision`: 0.989796
- `undertriage_rate`: 0.037000
- `overtriage_rate`: 0.036000
- `mean_absolute_error`: 0.078000

## Thresholds
- `1.5437, 2.7870, 3.3666, 4.0494`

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