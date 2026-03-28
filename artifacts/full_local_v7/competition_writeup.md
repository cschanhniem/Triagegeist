# Triagegeist Competition Writeup

## Executive Summary
This run uses a leakage-safe, text-first triage ensemble. The dominant signal is the complaint language, with complaint-memory lookup and sparse TF-IDF models carrying most of the discrimination. CatBoost remains in the stack as the structured clinical backstop for ambiguous, rare, and fallback cases.

The winning-safe addition in v7 is route-aware blending. Rows are split into lookup-strength regimes, and the ensemble is allowed to specialize only when a route-specific blend beats the global default by a real margin. This prevents overfitting decorative complexity onto a dataset that is already highly deterministic at the complaint level.

## Headline Validation
- Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v7`
- Quadratic weighted kappa: `0.999954`
- Accuracy: `0.999900`
- Urgent recall: `1.000000`
- Undertriage rate: `0.000037`
- Overtriage rate: `0.000063`
- Mean absolute error: `0.000100`

## Why This Dataset Wants Complaint-Centric Modeling
- Unique exact complaints in train: `4949`
- Unique exact complaints in test: `4412`
- Unseen exact complaint rows in test: `39` (`0.001950`)
- Unseen base-condition rows in test: `9` (`0.000450`)
- Training-row coverage from deterministic exact complaints: `0.997038`

The important consequence is simple. Most of the leaderboard is decided by how well the pipeline handles repeated or near-repeated complaint strings, not by a generic tabular foundation model. That is why complaint memory and sparse text stay at the center of the design.

## Why This Is Not Leakage
- The reported validation number is out-of-fold, not in-sample.
- `disposition` and `ed_los_hours` are excluded from every train and inference path.
- The deterministic exact-complaint override is a test-time inference rule and is not used to score OOF CV.
- Route-specific blends are only accepted when they beat the default path by measured OOF gain.
- The audit artifact `generalization_audit.md` makes the residual failure slice explicit instead of hiding it.

## Final Blend
- `complaint_memory` weight: `0.100`
- `catboost` weight: `0.300`
- `word_tfidf` weight: `0.100`
- `char_tfidf` weight: `0.500`

## Base Model Comparison
| Model | QWK | Accuracy | Undertriage | Urgent Recall |
|---|---:|---:|---:|---:|
| word_tfidf | 0.999112 | 0.998075 | 0.000313 | 1.000000 |
| char_tfidf | 0.999066 | 0.997975 | 0.000287 | 1.000000 |
| complaint_memory | 0.997895 | 0.998387 | 0.001613 | 0.995318 |
| catboost | 0.944938 | 0.879900 | 0.077025 | 0.985355 |

## Route Behavior
| Route | Rows | Share | Accuracy | Undertriage | Manual Review |
|---|---:|---:|---:|---:|---:|
| exact_deterministic | 78814 | 0.985175 | 1.000000 | 0.000000 | 0.000013 |
| fallback | 1009 | 0.012613 | 0.992071 | 0.002973 | 0.057483 |
| base_supported | 177 | 0.002213 | 1.000000 | 0.000000 | 0.000000 |

## Residual Error Budget
- Total OOF rows: `80000`
- Total OOF errors: `8`
- Error rate: `0.000100`
- Top error base condition: `acute angle closure glaucoma`
- Errors from that base condition: `8`

## Route Selection Notes
- `route:exact_deterministic`: used global default; route-specific gain below floor (gain=0.000007, floor=0.000100, train_rows=78814, test_rows=19776)
- `route:base_supported`: used global default; insufficient train rows for route-specific search (train_rows=177, test_rows=30, min_rows=200)
- `route:fallback`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1009, test_rows=194)

## Risk Review
| Group | Value | Rows | QWK | Urgent Recall | Undertriage |
|---|---|---:|---:|---:|---:|
| sex | Other | 1926 | 0.999761 | 1.000000 | 0.000519 |
| insurance_type | none | 6320 | 0.999855 | 1.000000 | 0.000158 |
| age_group | middle_aged | 27889 | 0.999950 | 1.000000 | 0.000072 |
| language | Finnish | 44134 | 0.999958 | 1.000000 | 0.000068 |
| site_id | SITE-OUL-01 | 15847 | 0.999971 | 1.000000 | 0.000063 |
| site_id | SITE-HEL-01 | 16161 | 0.999914 | 1.000000 | 0.000062 |
| site_id | SITE-TUR-01 | 16212 | 0.999943 | 1.000000 | 0.000062 |
| arrival_mode | walk-in | 38459 | 0.999976 | 1.000000 | 0.000052 |

## Structured Backstop Signals
| Feature | Importance |
|---|---:|
| news2_score | 14.145781 |
| pain_score | 10.132114 |
| pain_score_clean | 9.985179 |
| gcs_total | 7.637109 |
| complaint_mild | 6.743304 |
| spo2 | 6.431379 |
| mental_status_triage | 5.521591 |
| temperature_c | 5.053309 |
| num_prior_ed_visits_12m | 4.891081 |
| respiratory_rate | 3.534953 |
| mean_arterial_pressure | 3.210170 |
| heart_rate | 2.261252 |

## Conclusion
This run supports the same operational conclusion as the earlier smoke studies. The safest high-scoring path is not a heavyweight LLM or tabular foundation model. It is a complaint-centric hybrid with explicit memory, sparse text generalization, and a structured clinical backstop, all evaluated with undertriage-aware scoring.
