# Triagegeist Technical Appendix

Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v7`

## Full Base Model Metrics
| Model | QWK | Linear Kappa | Macro F1 | Weighted F1 | Accuracy | Adjacent Accuracy | Urgent Recall | Undertriage | Overtriage | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| word_tfidf | 0.999112 | 0.998316 | 0.994146 | 0.998087 | 0.998075 | 1.000000 | 1.000000 | 0.000313 | 0.001613 | 0.001925 |
| char_tfidf | 0.999066 | 0.998228 | 0.993850 | 0.997989 | 0.997975 | 1.000000 | 1.000000 | 0.000287 | 0.001737 | 0.002025 |
| complaint_memory | 0.997895 | 0.997730 | 0.995266 | 0.998372 | 0.998387 | 0.999025 | 0.995318 | 0.001613 | 0.000000 | 0.002587 |
| catboost | 0.944938 | 0.896073 | 0.889639 | 0.880058 | 0.879900 | 0.998750 | 0.985355 | 0.077025 | 0.043075 | 0.121350 |

## Blend Coefficients
| Blend Group | Feature | Coefficient | Rule |
|---|---|---:|---|
| global_default | complaint_memory | 0.100000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999943; argmax_qwk=0.999948; undertriage=0.000050; accuracy=0.999888 |
| global_default | catboost | 0.300000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999943; argmax_qwk=0.999948; undertriage=0.000050; accuracy=0.999888 |
| global_default | word_tfidf | 0.100000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999943; argmax_qwk=0.999948; undertriage=0.000050; accuracy=0.999888 |
| global_default | char_tfidf | 0.500000 | default blend before route overrides; train_rows=80000; test_rows=20000; selection_score=0.999943; argmax_qwk=0.999948; undertriage=0.000050; accuracy=0.999888 |
| route:exact_deterministic | status | 0.000007 | used global default; route-specific gain below floor (gain=0.000007, floor=0.000100, train_rows=78814, test_rows=19776) |
| route:base_supported | status | 177.000000 | used global default; insufficient train rows for route-specific search (train_rows=177, test_rows=30, min_rows=200) |
| route:fallback | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1009, test_rows=194) |
| prediction_strategy | thresholds | 0.999950 | selected over argmax strategy; threshold_qwk=0.999954; threshold_score=0.999950; argmax_qwk=0.999948; argmax_score=0.999943 |
| test_override | complaint_memory_exact_override_rows | 19776.000000 | applied only on test rows with exact complaint lookup support and deterministic training label |

## OOF Route Summary
| Route | Rows | Lookup Source | Accuracy | Undertriage | Manual Review | Mean Confidence |
|---|---:|---|---:|---:|---:|---:|
| exact_deterministic | 78814 | exact | 1.000000 | 0.000000 | 0.000013 | 0.935110 |
| fallback | 1009 | exact, global | 0.992071 | 0.002973 | 0.057483 | 0.874276 |
| base_supported | 177 | base | 1.000000 | 0.000000 | 0.000000 | 0.977602 |

## Group Metrics Snapshot
| Group | Value | Rows | QWK | Accuracy | Urgent Recall | Undertriage |
|---|---|---:|---:|---:|---:|---:|
| sex | Other | 1926 | 0.999761 | 0.999481 | 1.000000 | 0.000519 |
| insurance_type | none | 6320 | 0.999855 | 0.999684 | 1.000000 | 0.000158 |
| age_group | middle_aged | 27889 | 0.999950 | 0.999892 | 1.000000 | 0.000072 |
| language | Finnish | 44134 | 0.999958 | 0.999909 | 1.000000 | 0.000068 |
| site_id | SITE-OUL-01 | 15847 | 0.999971 | 0.999937 | 1.000000 | 0.000063 |
| site_id | SITE-HEL-01 | 16161 | 0.999914 | 0.999814 | 1.000000 | 0.000062 |
| site_id | SITE-TUR-01 | 16212 | 0.999943 | 0.999877 | 1.000000 | 0.000062 |
| arrival_mode | walk-in | 38459 | 0.999976 | 0.999948 | 1.000000 | 0.000052 |
| age_group | elderly | 21653 | 0.999957 | 0.999908 | 1.000000 | 0.000046 |
| arrival_mode | ambulance | 22404 | 0.999918 | 0.999821 | 1.000000 | 0.000045 |
| insurance_type | public | 48170 | 0.999971 | 0.999938 | 1.000000 | 0.000042 |
| sex | M | 37735 | 0.999963 | 0.999920 | 1.000000 | 0.000027 |
| sex | F | 40339 | 0.999954 | 0.999901 | 1.000000 | 0.000025 |
| age_group | young_adult | 23863 | 0.999961 | 0.999916 | 1.000000 | 0.000000 |
| insurance_type | private | 19915 | 0.999931 | 0.999849 | 1.000000 | 0.000000 |
| site_id | SITE-HEL-02 | 15912 | 0.999971 | 0.999937 | 1.000000 | 0.000000 |
| site_id | SITE-TMP-01 | 15868 | 0.999971 | 0.999937 | 1.000000 | 0.000000 |
| language | English | 8024 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| arrival_mode | transfer | 7987 | 0.999942 | 0.999875 | 1.000000 | 0.000000 |
| age_group | pediatric | 6595 | 0.999931 | 0.999848 | 1.000000 | 0.000000 |

## Top CatBoost Features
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
| news2_high | 2.171458 |
| gcs_concerning | 2.134951 |
| diastolic_bp | 2.118242 |
| complaint_length | 2.101006 |
| complaint_severe | 1.485201 |
| systolic_bp | 1.171073 |
| vitals_missing_count | 1.162895 |
| complaint_red_flag | 1.050536 |
| gcs_critical | 0.999112 |
| pain_high | 0.961143 |
| fever | 0.629511 |
| complaint_moderate | 0.480071 |
| spo2_concerning | 0.438534 |
| pulse_pressure | 0.388111 |
| complaint_token_count | 0.368932 |
| chief_complaint_system | 0.338372 |
| shock_index | 0.317258 |
| pain_not_recorded | 0.173117 |
