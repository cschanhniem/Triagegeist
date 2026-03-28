# Triagegeist Technical Appendix

Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v8d_exported_2fold`

## Full Base Model Metrics
| Model | QWK | Linear Kappa | Macro F1 | Weighted F1 | Accuracy | Adjacent Accuracy | Urgent Recall | Undertriage | Overtriage | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | 0.999809 | 0.999639 | 0.999221 | 0.999588 | 0.999587 | 1.000000 | 1.000000 | 0.000287 | 0.000125 | 0.000412 |
| char_tfidf | 0.999227 | 0.998534 | 0.994892 | 0.998333 | 0.998325 | 1.000000 | 1.000000 | 0.000338 | 0.001337 | 0.001675 |
| word_tfidf | 0.999095 | 0.998283 | 0.994042 | 0.998051 | 0.998038 | 1.000000 | 1.000000 | 0.000237 | 0.001725 | 0.001962 |
| complaint_memory | 0.993932 | 0.993961 | 0.989046 | 0.996130 | 0.996212 | 0.996925 | 0.984875 | 0.003788 | 0.000000 | 0.006862 |

## Blend Coefficients
| Blend Group | Feature | Coefficient | Rule |
|---|---|---:|---|
| global_default | complaint_memory | 0.050000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999950; argmax_qwk=0.999954; undertriage=0.000037; accuracy=0.999900 |
| global_default | catboost | 0.600000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999950; argmax_qwk=0.999954; undertriage=0.000037; accuracy=0.999900 |
| global_default | word_tfidf | 0.100000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999950; argmax_qwk=0.999954; undertriage=0.000037; accuracy=0.999900 |
| global_default | char_tfidf | 0.250000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999950; argmax_qwk=0.999954; undertriage=0.000037; accuracy=0.999900 |
| route:exact_deterministic | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=77779, test_rows=19776) |
| route:exact_ambiguous | complaint_memory | 0.000000 | applied route-specific blend; global_route_score=0.883274; score_gain=0.013551; train_rows=208; test_rows=76; selection_score=0.896825; argmax_qwk=0.898267; undertriage=0.014423; accuracy=0.966346 |
| route:exact_ambiguous | catboost | 0.750000 | applied route-specific blend; global_route_score=0.883274; score_gain=0.013551; train_rows=208; test_rows=76; selection_score=0.896825; argmax_qwk=0.898267; undertriage=0.014423; accuracy=0.966346 |
| route:exact_ambiguous | word_tfidf | 0.000000 | applied route-specific blend; global_route_score=0.883274; score_gain=0.013551; train_rows=208; test_rows=76; selection_score=0.896825; argmax_qwk=0.898267; undertriage=0.014423; accuracy=0.966346 |
| route:exact_ambiguous | char_tfidf | 0.250000 | applied route-specific blend; global_route_score=0.883274; score_gain=0.013551; train_rows=208; test_rows=76; selection_score=0.896825; argmax_qwk=0.898267; undertriage=0.014423; accuracy=0.966346 |
| route:base_supported | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=434, test_rows=30) |
| route:global_fallback | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1579, test_rows=118) |
| route:exact_ambiguous_specialist | status | -0.122451 | used route blend; specialist gain below floor (gain=-0.122451, floor=0.000100, route_score=0.896825, specialist_score=0.774374, train_rows=208, test_rows=76) |
| prediction_strategy | thresholds | 0.999969 | selected over argmax strategy; threshold_qwk=0.999971; threshold_score=0.999969; argmax_qwk=0.999960; argmax_score=0.999956 |
| test_override | complaint_memory_exact_override_rows | 19776.000000 | applied only on test rows with exact complaint lookup support and deterministic training label |

## OOF Route Summary
| Route | Rows | Lookup Source | Accuracy | Undertriage | Manual Review | Mean Confidence |
|---|---:|---|---:|---:|---:|---:|
| exact_deterministic | 77779 | exact | 1.000000 | 0.000000 | 0.000090 | 0.984539 |
| global_fallback | 1579 | exact, global | 1.000000 | 0.000000 | 0.000000 | 0.971900 |
| base_supported | 434 | base | 1.000000 | 0.000000 | 0.000000 | 0.987516 |
| exact_ambiguous | 208 | exact | 0.975962 | 0.009615 | 0.105769 | 0.768701 |

## Group Metrics Snapshot
| Group | Value | Rows | QWK | Accuracy | Urgent Recall | Undertriage |
|---|---|---:|---:|---:|---:|---:|
| sex | Other | 1926 | 0.999761 | 0.999481 | 1.000000 | 0.000519 |
| insurance_type | none | 6320 | 0.999855 | 0.999684 | 1.000000 | 0.000158 |
| age_group | middle_aged | 27889 | 0.999950 | 0.999892 | 1.000000 | 0.000072 |
| site_id | SITE-OUL-01 | 15847 | 0.999971 | 0.999937 | 1.000000 | 0.000063 |
| site_id | SITE-TUR-01 | 16212 | 0.999943 | 0.999877 | 1.000000 | 0.000062 |
| language | Finnish | 44134 | 0.999969 | 0.999932 | 1.000000 | 0.000045 |
| arrival_mode | ambulance | 22404 | 0.999938 | 0.999866 | 1.000000 | 0.000045 |
| arrival_mode | walk-in | 38459 | 0.999976 | 0.999948 | 1.000000 | 0.000026 |
| sex | F | 40339 | 0.999977 | 0.999950 | 1.000000 | 0.000025 |
| insurance_type | public | 48170 | 0.999990 | 0.999979 | 1.000000 | 0.000021 |
| sex | M | 37735 | 0.999975 | 0.999947 | 1.000000 | 0.000000 |
| age_group | young_adult | 23863 | 0.999981 | 0.999958 | 1.000000 | 0.000000 |
| age_group | elderly | 21653 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| insurance_type | private | 19915 | 0.999954 | 0.999900 | 1.000000 | 0.000000 |
| site_id | SITE-HEL-01 | 16161 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| site_id | SITE-HEL-02 | 15912 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| site_id | SITE-TMP-01 | 15868 | 0.999942 | 0.999874 | 1.000000 | 0.000000 |
| language | English | 8024 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| arrival_mode | transfer | 7987 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| age_group | pediatric | 6595 | 0.999931 | 0.999848 | 1.000000 | 0.000000 |

## Top CatBoost Features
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
| age_group | 0.389795 |
| num_prior_ed_visits_12m | 0.342631 |
| respiratory_rate | 0.322199 |
| tachypnea | 0.251450 |
| sex | 0.249180 |
| complaint_token_count | 0.175614 |
| insurance_type | 0.171614 |
| arrival_month | 0.149894 |
| temperature_c | 0.144575 |
| arrival_season | 0.125102 |
| pain_location | 0.117596 |
| systolic_bp | 0.101674 |
| news2_high | 0.087003 |
| language | 0.079004 |
| pain_high | 0.073656 |
| pulse_pressure | 0.039235 |
| num_comorbidities | 0.036112 |
| triage_nurse_id | 0.029169 |
