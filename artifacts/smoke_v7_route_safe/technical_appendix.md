# Triagegeist Technical Appendix

Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/smoke_v7_route_safe`

## Full Base Model Metrics
| Model | QWK | Linear Kappa | Macro F1 | Weighted F1 | Accuracy | Adjacent Accuracy | Urgent Recall | Undertriage | Overtriage | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| char_tfidf | 0.989312 | 0.986824 | 0.964783 | 0.987698 | 0.987800 | 0.998200 | 0.991354 | 0.006200 | 0.006000 | 0.015000 |
| word_tfidf | 0.976356 | 0.979947 | 0.962334 | 0.986310 | 0.986400 | 0.994400 | 0.974063 | 0.007600 | 0.006000 | 0.022800 |
| catboost | 0.933640 | 0.874654 | 0.871054 | 0.855834 | 0.855600 | 0.999000 | 0.973103 | 0.090800 | 0.053600 | 0.145400 |
| complaint_memory | 0.783696 | 0.756840 | 0.769192 | 0.820008 | 0.820200 | 0.929800 | 0.646494 | 0.073800 | 0.106000 | 0.250000 |

## Blend Coefficients
| Blend Group | Feature | Coefficient | Rule |
|---|---|---:|---|
| global_default | complaint_memory | 0.300000 | default blend before route overrides; train_rows=5000; test_rows=1000; selection_score=0.998788; argmax_qwk=0.998888; undertriage=0.001000; accuracy=0.998200 |
| global_default | catboost | 0.300000 | default blend before route overrides; train_rows=5000; test_rows=1000; selection_score=0.998788; argmax_qwk=0.998888; undertriage=0.001000; accuracy=0.998200 |
| global_default | word_tfidf | 0.200000 | default blend before route overrides; train_rows=5000; test_rows=1000; selection_score=0.998788; argmax_qwk=0.998888; undertriage=0.001000; accuracy=0.998200 |
| global_default | char_tfidf | 0.200000 | default blend before route overrides; train_rows=5000; test_rows=1000; selection_score=0.998788; argmax_qwk=0.998888; undertriage=0.001000; accuracy=0.998200 |
| route:exact_deterministic | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=758, test_rows=381) |
| route:base_supported | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1370, test_rows=195) |
| route:fallback | status | 0.000000 | used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=2872, test_rows=424) |
| prediction_strategy | argmax | 0.998788 | selected over threshold strategy; argmax_qwk=0.998888; argmax_score=0.998788; threshold_qwk=0.981649; threshold_score=0.978749 |
| test_override | complaint_memory_exact_override_rows | 381.000000 | applied only on test rows with exact complaint lookup support and deterministic training label |

## OOF Route Summary
| Route | Rows | Lookup Source | Accuracy | Undertriage | Manual Review | Mean Confidence |
|---|---:|---|---:|---:|---:|---:|
| fallback | 2872 | base, exact, global | 0.996866 | 0.001741 | 0.082869 | 0.737150 |
| base_supported | 1370 | base | 1.000000 | 0.000000 | 0.000000 | 0.853236 |
| exact_deterministic | 758 | exact | 1.000000 | 0.000000 | 0.000000 | 0.853068 |

## Group Metrics Snapshot
| Group | Value | Rows | QWK | Accuracy | Urgent Recall | Undertriage |
|---|---|---:|---:|---:|---:|---:|
| sex | Other | 114 | 0.996118 | 0.991228 | 1.000000 | 0.008772 |
| language | Somali | 181 | 0.995488 | 0.988950 | 1.000000 | 0.005525 |
| insurance_type | military | 200 | 0.997462 | 0.995000 | 1.000000 | 0.005000 |
| language | Arabic | 236 | 0.998206 | 0.995763 | 1.000000 | 0.004237 |
| age_group | pediatric | 413 | 0.997520 | 0.995157 | 1.000000 | 0.002421 |
| arrival_mode | ambulance | 1415 | 0.997785 | 0.997173 | 0.993590 | 0.002120 |
| site_id | SITE-TUR-01 | 1021 | 0.996713 | 0.996082 | 0.990741 | 0.001959 |
| site_id | SITE-OUL-01 | 1045 | 0.999103 | 0.998086 | 1.000000 | 0.001914 |
| language | English | 529 | 0.999158 | 0.998110 | 1.000000 | 0.001890 |
| sex | F | 2472 | 0.998511 | 0.997977 | 0.996161 | 0.001214 |
| age_group | middle_aged | 1728 | 0.999169 | 0.998264 | 0.997093 | 0.001157 |
| insurance_type | public | 2928 | 0.998735 | 0.998292 | 0.998366 | 0.001025 |
| site_id | SITE-HEL-02 | 995 | 0.999056 | 0.997990 | 1.000000 | 0.001005 |
| arrival_mode | walk-in | 2374 | 0.999599 | 0.999158 | 1.000000 | 0.000842 |
| insurance_type | private | 1318 | 0.999649 | 0.999241 | 0.996310 | 0.000759 |
| language | Finnish | 2747 | 0.998778 | 0.998544 | 0.996344 | 0.000728 |
| age_group | elderly | 1383 | 0.999384 | 0.998554 | 1.000000 | 0.000723 |
| age_group | young_adult | 1476 | 0.998396 | 0.998645 | 0.996429 | 0.000678 |
| sex | M | 2414 | 0.999419 | 0.998757 | 1.000000 | 0.000414 |
| site_id | SITE-HEL-01 | 980 | 0.999535 | 0.998980 | 1.000000 | 0.000000 |

## Top CatBoost Features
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
| mean_arterial_pressure | 1.834069 |
| complaint_length | 1.442292 |
| diastolic_bp | 1.439337 |
| gcs_critical | 1.233946 |
| fever | 1.030714 |
| pain_high | 0.956454 |
| shock_index | 0.950205 |
| chief_complaint_system | 0.899562 |
| systolic_bp | 0.851316 |
| gcs_concerning | 0.814283 |
| triage_nurse_id | 0.755406 |
| shift | 0.744635 |
| vitals_missing_count | 0.634032 |
| age_group | 0.631639 |
| arrival_season | 0.625746 |
| site_id | 0.560943 |
| arrival_day | 0.527854 |
| pain_location | 0.476203 |
