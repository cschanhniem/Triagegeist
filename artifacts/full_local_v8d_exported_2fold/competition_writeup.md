# Triagegeist Competition Writeup

## Executive Summary
This run uses a leakage-safe, text-first triage ensemble. The dominant signal is the complaint language, with complaint-memory lookup and sparse TF-IDF models carrying most of the discrimination. CatBoost remains in the stack as the structured clinical backstop for ambiguous, rare, and fallback cases.

The winning-safe addition in v7 is route-aware blending. Rows are split into lookup-strength regimes, and the ensemble is allowed to specialize only when a route-specific blend beats the global default by a real margin. This prevents overfitting decorative complexity onto a dataset that is already highly deterministic at the complaint level.

## Headline Validation
- Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v8d_exported_2fold`
- Quadratic weighted kappa: `0.999971`
- Accuracy: `0.999938`
- Urgent recall: `1.000000`
- Undertriage rate: `0.000025`
- Overtriage rate: `0.000037`
- Mean absolute error: `0.000063`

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
- `complaint_memory` weight: `0.050`
- `catboost` weight: `0.600`
- `word_tfidf` weight: `0.100`
- `char_tfidf` weight: `0.250`

## Base Model Comparison
| Model | QWK | Accuracy | Undertriage | Urgent Recall |
|---|---:|---:|---:|---:|
| catboost | 0.999809 | 0.999587 | 0.000287 | 1.000000 |
| char_tfidf | 0.999227 | 0.998325 | 0.000338 | 1.000000 |
| word_tfidf | 0.999095 | 0.998038 | 0.000237 | 1.000000 |
| complaint_memory | 0.993932 | 0.996212 | 0.003788 | 0.984875 |

## Route Behavior
| Route | Rows | Share | Accuracy | Undertriage | Manual Review |
|---|---:|---:|---:|---:|---:|
| exact_deterministic | 77779 | 0.972237 | 1.000000 | 0.000000 | 0.000090 |
| global_fallback | 1579 | 0.019738 | 1.000000 | 0.000000 | 0.000000 |
| base_supported | 434 | 0.005425 | 1.000000 | 0.000000 | 0.000000 |
| exact_ambiguous | 208 | 0.002600 | 0.975962 | 0.009615 | 0.105769 |

## Residual Error Budget
- Total OOF rows: `80000`
- Total OOF errors: `5`
- Error rate: `0.000063`
- Top error base condition: `acute angle closure glaucoma`
- Errors from that base condition: `5`

## Route Selection Notes
- `route:exact_deterministic`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=77779, test_rows=19776)
- `route:exact_ambiguous`: applied route-specific blend; global_route_score=0.883274; score_gain=0.013551; train_rows=208; test_rows=76; selection_score=0.896825; argmax_qwk=0.898267; undertriage=0.014423; accuracy=0.966346
- `route:base_supported`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=434, test_rows=30)
- `route:global_fallback`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1579, test_rows=118)
- `route:exact_ambiguous_specialist`: used route blend; specialist gain below floor (gain=-0.122451, floor=0.000100, route_score=0.896825, specialist_score=0.774374, train_rows=208, test_rows=76)

## Risk Review
| Group | Value | Rows | QWK | Urgent Recall | Undertriage |
|---|---|---:|---:|---:|---:|
| sex | Other | 1926 | 0.999761 | 1.000000 | 0.000519 |
| insurance_type | none | 6320 | 0.999855 | 1.000000 | 0.000158 |
| age_group | middle_aged | 27889 | 0.999950 | 1.000000 | 0.000072 |
| site_id | SITE-OUL-01 | 15847 | 0.999971 | 1.000000 | 0.000063 |
| site_id | SITE-TUR-01 | 16212 | 0.999943 | 1.000000 | 0.000062 |
| language | Finnish | 44134 | 0.999969 | 1.000000 | 0.000045 |
| arrival_mode | ambulance | 22404 | 0.999938 | 1.000000 | 0.000045 |
| arrival_mode | walk-in | 38459 | 0.999976 | 1.000000 | 0.000026 |

## Structured Backstop Signals
| Feature | Importance |
|---|---:|
| complaint_family | 74.352527 |
| chief_complaint_system | 12.286591 |
| gcs_total | 1.753331 |
| complaint_mild | 1.588116 |
| mental_status_triage | 1.510597 |
| news2_score | 1.470686 |
| pain_score | 1.304843 |
| gcs_critical | 0.739589 |
| complaint_length | 0.505482 |
| pain_score_clean | 0.469184 |
| spo2 | 0.417498 |
| mean_arterial_pressure | 0.399021 |

## Conclusion
This run supports the same operational conclusion as the earlier smoke studies. The safest high-scoring path is not a heavyweight LLM or tabular foundation model. It is a complaint-centric hybrid with explicit memory, sparse text generalization, and a structured clinical backstop, all evaluated with undertriage-aware scoring.
