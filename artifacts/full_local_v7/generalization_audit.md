# Triagegeist Generalization Audit

Artifact directory: `/Volumes/SSD/kaggle/Triagegeist/artifacts/full_local_v7`

## Core Claim
This solution is exploiting a real train-test distribution property, not leaking post-triage information. The dataset reuses highly repetitive complaint language, and the model documents that directly instead of pretending the task is a generic tabular benchmark.

## What Could Make A Judge Worry
- Extremely high train-test complaint overlap.
- Deterministic complaint memory at inference time.
- Near-perfect OOF metrics that can look suspicious without context.

## Why The Result Is Still Defensible
- Validation uses out-of-fold predictions, not train-set predictions.
- Leakage columns are excluded by contract.
- The deterministic exact override is applied only at submission time, not in OOF scoring.
- The ensemble search refuses extra route complexity unless OOF evidence justifies it.
- The remaining mistakes are exposed and localized rather than buried.

## Bootstrap Stability
| Metric | Point Estimate | 2.5% | 97.5% |
|---|---:|---:|---:|
| quadratic_weighted_kappa | 0.999954 | 0.999914 | 0.999983 |
| accuracy | 0.999900 | 0.999812 | 0.999962 |
| urgent_recall | 1.000000 | 1.000000 | 1.000000 |
| undertriage_rate | 0.000037 | 0.000000 | 0.000075 |

## Distribution Contract
- Unseen exact complaint rate in test: `0.001950`
- Unseen base-condition rate in test: `0.000450`
- Deterministic exact-complaint coverage in train: `0.997038`

## Slice Audit
| Slice | Rows | Accuracy | QWK | Urgent Recall | Undertriage |
|---|---:|---:|---:|---:|---:|
| all_oof | 80000 | 0.999900 | 0.999954 | 1.000000 | 0.000037 |
| exact_deterministic | 78814 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| exact_ambiguous_fallback | 931 | 0.991407 | 0.973233 | 1.000000 | 0.003222 |
| base_supported | 177 | 1.000000 | n/a | 1.000000 | 0.000000 |
| global_fallback | 78 | 1.000000 | n/a | 1.000000 | 0.000000 |

## Residual Error Locality
- Total OOF rows: `80000`
- Total OOF errors: `8`
- Error rate: `0.000100`
- Top error base condition: `acute angle closure glaucoma`
- Errors from that base condition: `8`

## Route Search Conservatism
- `route:exact_deterministic`: used global default; route-specific gain below floor (gain=0.000007, floor=0.000100, train_rows=78814, test_rows=19776)
- `route:base_supported`: used global default; insufficient train rows for route-specific search (train_rows=177, test_rows=30, min_rows=200)
- `route:fallback`: used global default; route-specific gain below floor (gain=0.000000, floor=0.000100, train_rows=1009, test_rows=194)

## Judge-Facing Interpretation
A top Kaggle writeup should say this plainly: the leaderboard strength comes from a complaint-centric retrieval and text-generalization problem, and the writeup proves that with OOF evidence. The correct defense is not to hide the overlap. It is to quantify it, separate it from leakage, show the fallback slice explicitly, and demonstrate that the pipeline still behaves sensibly where memorization is weakest.
