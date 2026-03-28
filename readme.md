# Triagegeist

## Overview
This folder now contains a real solution scaffold for the Triagegeist triage-acuity challenge rather than only raw competition assets and copied sample notebooks.

The current direction is a leakage-safe hybrid:
- complaint-memory prior plus text-first triage modeling on `chief_complaint_raw`
- CatBoost clinical backstop on vitals, context, and comorbidity history
- route-aware discrete ensemble selection with undertriage-aware scoring

That choice is deliberate. On a local March 28, 2026 holdout benchmark, complaint-text models were dramatically stronger than structured boosters alone, which means the synthetic complaint language is the dominant signal in this dataset. The tabular models still matter, but mainly as guardrails for unseen or ambiguous text.

An additional competition-specific insight emerged after auditing the data directly: exact complaint overlap between train and test is extremely high, and most complaint strings are single-label deterministic in train. The package now treats that as a lexicon-memory prior for winning-safe inference, while still keeping a clinically plausible text-plus-structured ensemble around it.

## Why This Beats The Sample Code
- Keeps the strongest sample-code ideas: leakage control, out-of-fold validation, calibration-friendly probability modeling, and subgroup review.
- Fixes the weakest parts: notebook sprawl, duplicated files, runtime-heavy gimmicks, and claims that outpace the validation.
- Separates reusable code from notebook-facing presentation, so the submission path is testable and maintainable.

## Structure
- `data/`: competition files and source notes
- `sample-code/`: imported competitor examples used for audit only
- `src/triagegeist/`: reusable package for loading data, feature engineering, evaluation, and modeling
- `scripts/run_competitive_pipeline.py`: end-to-end runner that writes submission and audit artifacts
- `scripts/build_competition_writeup.py`: artifact-driven writeup generator for judge-facing summaries and appendices
- `notebooks/build_kaggle_submission_notebook.py`: source-of-truth builder for the Kaggle runner notebook
- `notebooks/triagegeist_submission_notebook.ipynb`: generated Kaggle notebook wrapper
- `docs/pipeline_diagrams.md`: flow, sequence, state, and data-flow diagrams
- `plan.md`: active execution plan
- `plan_v7.md`: current winning-safe sprint plan
- `SKILL.md`: contributor workflow for extending the winning-safe path

## Quick Start
Smoke run:

```bash
python3 Triagegeist/scripts/run_competitive_pipeline.py \
  --folds 2 \
  --artifacts-dir Triagegeist/artifacts/smoke
```

Full run:

```bash
python3 Triagegeist/scripts/run_competitive_pipeline.py \
  --folds 5 \
  --artifacts-dir Triagegeist/artifacts/full
```

The runner now prints stage-level and fold-level progress logs with elapsed time and fold metrics during training.
For the current local benchmark, the strongest validated artifact is:
`Triagegeist/artifacts/submission_candidate_v2`

Writeups from an artifact directory:

```bash
python3 Triagegeist/scripts/build_competition_writeup.py \
  --artifacts-dir Triagegeist/artifacts/full
```

Build the Kaggle notebook:

```bash
python3 Triagegeist/notebooks/build_kaggle_submission_notebook.py
```

The generated notebook reconstructs the current package under `/kaggle/working`, auto-detects the attached competition data, runs the pipeline, rebuilds the neutral reports, and copies `submission.csv` to `/kaggle/working/submission.csv`.

Blend saved runs:

```bash
python3 Triagegeist/scripts/blend_saved_runs.py \
  --run-dir Triagegeist/artifacts/full_local_v8d_exported_5fold \
  --run-dir Triagegeist/artifacts/submission_candidate_v2 \
  --artifacts-dir Triagegeist/artifacts/blend_v8d
```

## Output Artifacts
Each run writes:
- `submission.csv`
- `oof_probabilities.npy`
- `test_probabilities.npy`
- `oof_predictions.csv`
- `group_metrics.csv`
- `catboost_feature_importance.csv`
- `meta_coefficients.csv`
- `cv_metrics.json`
- `base_model_metrics.json`
- `complaint_overlap.json`
- `run_summary.md`
- `competition_writeup.md` after running the writeup builder
- `technical_appendix.md` after running the writeup builder
- `generalization_audit.md` after running the writeup builder

## Modeling Notes
- `disposition` and `ed_los_hours` are always excluded as post-triage leakage.
- Complaint overlap statistics are written explicitly so the notebook can justify any lexicon-memory logic with measured evidence.
- Text is modeled twice: word n-grams and character n-grams.
- Structured data is modeled with CatBoost by default.
- LightGBM is optional, not the default path.
- The final combiner uses a discrete weight search across base models and scores candidates with a kappa-minus-undertriage objective.
- Blending is route-aware: deterministic exact complaints, strong exact matches, strong base-condition matches, and fallback rows can use different validated weight vectors.
- Run artifacts now also export OOF and test probability arrays so whole-pipeline blends can be searched without retraining base models.
- For test-time submission, deterministic exact-complaint memory can override the ensemble on rows with strong training support.
- Final predictions come from a route-aware probability blend plus ordinal strategy selection.
- Safety review focuses on urgent recall and undertriage, not just overall accuracy.
- Kaggle notebook logic is generated from source, not maintained as hand-edited notebook cells.

## Mermaid Diagram
```mermaid
flowchart LR
    A["Competition CSVs"] --> B["Canonical Join"]
    B --> C["Clinical Feature Engineering"]
    C --> D["Complaint Memory"]
    C --> E["Word + Char TF-IDF"]
    C --> F["CatBoost"]
    D --> G["Route-Aware Blend Router"]
    E --> G
    F --> G
    G --> H["Argmax vs Threshold Selection"]
    H --> I["Deterministic Exact Override"]
    I --> J["submission.csv"]
    H --> K["Safety and Equity Audit"]
```
# Triagegeist
