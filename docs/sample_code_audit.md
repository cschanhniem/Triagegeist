# Sample-Code Audit

## Summary
The `sample-code/` folder contains several notebook variants with overlapping ideas. They are useful as pattern references, but they are not a maintainable solution base.

## Best Practices To Reuse
- Explicit leakage removal for `disposition` and `ed_los_hours`
- Joining `patient_history.csv` and `chief_complaints.csv`
- Stratified out-of-fold validation
- Ordinal-aware metrics such as weighted kappa
- Fairness and undertriage discussion
- Probability stacking and threshold tuning

## Common Weaknesses
- Duplicated notebooks with the same content
- Notebook-only implementation and repeated code blocks
- Heavy runtime choices with weak payoff
- Presentation layers that exceed their modeling value
- Claims that are stronger than the supporting validation

## Notebook Notes
| Notebook | Strengths | Weaknesses | Keep? |
|---|---|---|---|
| `gb-ensembles-triagegeist.ipynb` | Best overall structure, leakage discipline, stacking, calibration, fairness section | Still notebook-bound and somewhat overbuilt | Yes, as design reference |
| `gb-ensembles-triagegeist (1).ipynb` | Duplicate of the notebook above | Pure duplicate | No |
| `no-no-no-more-leak.ipynb` | Strong leakage discussion, merges all tables | Uses heavy BERT path, accuracy-centric reporting, debugging clutter | Partially |
| `triagegeistmodel.ipynb` | Good clinical framing, missingness logic, equity framing | Includes LLM simulator and extra interface complexity not needed for winning | Partially |
| `triagegeistmodel (1).ipynb` | Duplicate | Duplicate | No |
| `triagegeistmodel (2).ipynb` | Duplicate | Duplicate | No |
| `triagegeist-ai-triage-solution.ipynb` | Simple ensemble concept | Thin validation and weak reproducibility | No |
| `triagegeist-ensemble-final.ipynb` | Clean presentation | Uses synthetic data generation instead of the actual competition dataset | No |
| `predicting-emergency-triage-acuity.ipynb` | Minimal and easy to read | Too thin to rely on | No |
| `simpl.ipynb` | Broad experimentation | Incoherent stack and unnecessary AutoML dependency | No |

## Design Decision
The working package in `src/triagegeist/` keeps the best ideas from the first and third notebook families, then removes the notebook sprawl, heavyweight demo layers, and reproducibility gaps.
