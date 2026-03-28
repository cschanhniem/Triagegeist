# Triagegeist Competition Writeup

## Executive Summary
This run uses a leakage-safe, text-first triage ensemble. The dominant signal is the complaint language, with complaint-memory lookup and sparse TF-IDF models carrying most of the discrimination. CatBoost remains in the stack as the structured clinical backstop for ambiguous, rare, and fallback cases.

The winning-safe addition in v7 is route-aware blending. Rows are split into lookup-strength regimes, and the ensemble is allowed to specialize only when a route-specific blend beats the global default by a real margin. This prevents overfitting decorative complexity onto a dataset that is already highly deterministic at the complaint level.

## Headline Validation
- Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/smoke_v7_route_safe`
- Quadratic weighted kappa: `0.998888`
- Accuracy: `0.998200`
- Urgent recall: `0.998079`
- Undertriage rate: `0.001000`
- Overtriage rate: `0.000800`
- Mean absolute error: `0.002000`

## Why This Dataset Wants Complaint-Centric Modeling
- Unique exact complaints in train: `4949`
- Unique exact complaints in test: `4412`
- Unseen exact complaint rows in test: `39` (`0.001950`)
- Unseen base-condition rows in test: `9` (`0.000450`)
- Training-row coverage from deterministic exact complaints: `0.997038`

The important consequence is simple. Most of the leaderboard is decided by how well the pipeline handles repeated or near-repeated complaint strings, not by a generic tabular foundation model. That is why complaint memory and sparse text stay at the center of the design.

## Final Blend
- `complaint_memory` weight: `0.300`
- `catboost` weight: `0.300`
- `word_tfidf` weight: `0.200`
- `char_tfidf` weight: `0.200`

## Base Model Comparison
| Model | QWK | Accuracy | Undertriage | Urgent Recall |
|---|---:|---:|---:|---:|
| char_tfidf | 0.989312 | 0.987800 | 0.006200 | 0.991354 |
| word_tfidf | 0.976356 | 0.986400 | 0.007600 | 0.974063 |
| catboost | 0.933640 | 0.855600 | 0.090800 | 0.973103 |
| complaint_memory | 0.783696 | 0.820200 | 0.073800 | 0.646494 |

## Route Behavior
| Route | Rows | Share | Accuracy | Undertriage | Manual Review |
|---|---:|---:|---:|---:|---:|
| fallback | 2872 | 0.574400 | 0.996866 | 0.001741 | 0.082869 |
| base_supported | 1370 | 0.274000 | 1.000000 | 0.000000 | 0.000000 |
| exact_deterministic | 758 | 0.151600 | 1.000000 | 0.000000 | 0.000000 |

## Route Selection Notes
- `route:exact_deterministic`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=758, test_rows=381)
- `route:base_supported`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1370, test_rows=195)
- `route:fallback`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=2872, test_rows=424)

## Risk Review
| Group | Value | Rows | QWK | Urgent Recall | Undertriage |
|---|---|---:|---:|---:|---:|
| sex | Other | 114 | 0.996118 | 1.000000 | 0.008772 |
| language | Somali | 181 | 0.995488 | 1.000000 | 0.005525 |
| insurance_type | military | 200 | 0.997462 | 1.000000 | 0.005000 |
| language | Arabic | 236 | 0.998206 | 1.000000 | 0.004237 |
| age_group | pediatric | 413 | 0.997520 | 1.000000 | 0.002421 |
| arrival_mode | ambulance | 1415 | 0.997785 | 0.993590 | 0.002120 |
| site_id | SITE-TUR-01 | 1021 | 0.996713 | 0.990741 | 0.001959 |
| site_id | SITE-OUL-01 | 1045 | 0.999103 | 1.000000 | 0.001914 |

## Structured Backstop Signals
| Feature | Importance |
|---|---:|
| news2_score | 14.629272 |
| pain_score | 7.456842 |
| pain_score_clean | 7.282891 |
| mental_status_triage | 6.824971 |
| spo2 | 6.638746 |
| gcs_total | 6.401571 |
| news2_high | 6.250557 |
| complaint_mild | 5.709383 |
| temperature_c | 4.904469 |
| respiratory_rate | 4.062797 |
| num_prior_ed_visits_12m | 3.350172 |
| heart_rate | 2.957880 |

## Conclusion
This run supports the same operational conclusion as the earlier smoke studies. The safest high-scoring path is not a heavyweight LLM or tabular foundation model. It is a complaint-centric hybrid with explicit memory, sparse text generalization, and a structured clinical backstop, all evaluated with undertriage-aware scoring.
