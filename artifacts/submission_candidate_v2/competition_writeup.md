# Triagegeist Competition Writeup

## Clinical Problem Statement
This submission targets one specific triage task: predicting emergency severity at the moment of intake from pre-disposition information only. The intended use is clinician decision support, not autonomous triage replacement. The practical goal is to reduce missed high-risk cases and lower undertriage without hiding uncertainty.

## Data Disclosure
- Dataset used: the public Kaggle dataset `adrininfantesromero/triagegeist-data`, which contains the synthetic Triagegeist benchmark tables used in this submission.
- Files used: `train.csv`, `test.csv`, `chief_complaints.csv`, `patient_history.csv`, and `sample_submission.csv`.
- No external datasets, pretrained language models, or private hospital resources are used in this submission.
- This submission uses only the public Kaggle-hosted dataset attached to the notebook and does not require credentialed or restricted-access data.
- Post-triage fields `disposition` and `ed_los_hours` are excluded from every modeling path.

## Executive Summary
This run uses a leakage-safe, text-first triage ensemble. The dominant signal is the complaint language, with complaint-memory lookup and sparse TF-IDF models carrying most of the discrimination. CatBoost remains in the stack as the structured clinical backstop for ambiguous, rare, and fallback cases.

The key architectural addition is route-aware blending. Rows are split into lookup-strength regimes, and the ensemble is allowed to specialize only when a route-specific blend beats the global default by a real margin. This prevents overfitting decorative complexity onto a dataset that is already highly deterministic at the complaint level.

## Methodology
- Build one canonical intake frame by joining structured intake tables, complaint text, and patient history on `patient_id`.
- Engineer leakage-safe clinical features, complaint normalization features, and missingness-aware triage signals.
- Train four model components: complaint memory, word TF-IDF, character TF-IDF, and CatBoost.
- Search blend weights with out-of-fold probabilities only and score candidates with weighted kappa minus undertriage penalty.
- Use route-aware blending so deterministic complaints, ambiguous exact complaints, and fallback cases are not forced through one global mix.
- Select the final prediction rule by comparing argmax against ordinal thresholds on out-of-fold predictions.

## Results
- Quadratic weighted kappa: `0.999971`
- Accuracy: `0.999938`
- Urgent recall: `1.000000`
- Undertriage rate: `0.000025`
- Overtriage rate: `0.000037`
- Mean absolute error: `0.000063`

## Key Findings
- Unique exact complaints in train: `4949`
- Unique exact complaints in test: `4412`
- Unseen exact complaint rows in test: `39` (`0.001950`)
- Unseen base-condition rows in test: `9` (`0.000450`)
- Training-row coverage from deterministic exact complaints: `0.997038`

The important consequence is simple. Most of the leaderboard is decided by how well the pipeline handles repeated or near-repeated complaint strings, not by a generic tabular foundation model. That is why complaint memory and sparse text stay at the center of the design.

## Novelty and Impact Potential
The novel part of this submission is not a bigger model. It is the framing. The notebook treats this benchmark as a complaint-centric triage support problem, audits the train-test overlap directly, and uses route-aware blending to separate deterministic repeats from ambiguous fallback cases.

That matters clinically because a usable triage assistant should be safest where uncertainty is highest. The pipeline therefore combines exact-complaint memory for stable repeats, a structured clinical backstop for ambiguous cases, and explicit manual-review signals rather than pretending all rows deserve the same automation confidence.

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

## Limitations
- The dataset is synthetic, so strong internal validation does not imply immediate real-world deployment readiness.
- Complaint overlap between train and test is unusually high, which makes retrieval-style behavior more powerful than it would be in a harder distribution shift setting.
- Remaining errors are concentrated in a small exact-ambiguous complaint family, so the model is not uniformly perfect across all presentation types.
- This submission focuses on acuity prediction at intake; it does not model downstream waiting-room deterioration or clinician workflow integration.

## Reproducibility Notes
- The Kaggle notebook runs end to end with fixed random seed `42` and the validated `2`-fold submission setting.
- The notebook rebuilds the maintained package under `/kaggle/working` rather than relying on hidden local files.
- Outputs include `submission.csv`, out-of-fold diagnostics, and neutral Markdown reports for auditability.

## Conclusion
This submission addresses a clinically meaningful triage problem with a method that is simple enough to audit, strong enough to score at the top end of local validation, and honest about where it remains brittle. The main technical insight is that complaint language dominates this benchmark, but the clinically safer solution is not pure memorization. It is a complaint-centric hybrid with an explicit structured backstop and undertriage-aware selection.
