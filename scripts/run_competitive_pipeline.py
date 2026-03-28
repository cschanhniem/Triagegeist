from __future__ import annotations

import argparse
import json
import os
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
MPLCONFIGDIR = ROOT / ".mplconfig"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from triagegeist import (  # noqa: E402
    EnsembleConfig,
    TriageEnsemble,
    assemble_competition_frames,
    canonicalize_complaint,
    compute_group_metrics,
    engineer_features,
    extract_base_condition,
    extract_condition_family,
    load_competition_tables,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Triagegeist competitive pipeline.")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-rows", type=int, default=0, help="Optional stratified train-row cap for smoke tests.")
    parser.add_argument("--test-rows", type=int, default=0, help="Optional test-row cap for smoke tests.")
    return parser


def main() -> None:
    run_start = perf_counter()
    args = build_argument_parser().parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    config = EnsembleConfig(n_folds=args.folds, random_state=args.seed)
    log_step("loading competition tables")
    tables = load_competition_tables(args.data_dir)
    log_step("assembling competition frames")
    train_frame, test_frame = assemble_competition_frames(tables)
    overlap_stats = build_complaint_overlap_stats(train_frame, test_frame)
    if args.train_rows:
        sampled_frames = []
        total_rows = len(train_frame)
        for _, frame in train_frame.groupby("triage_acuity"):
            sample_size = min(
                len(frame),
                max(1, int(round(args.train_rows * len(frame) / total_rows))),
            )
            sampled_frames.append(frame.sample(n=sample_size, random_state=args.seed))
        train_frame = pd.concat(sampled_frames, ignore_index=True)
    if args.test_rows:
        test_frame = test_frame.sample(n=min(args.test_rows, len(test_frame)), random_state=args.seed).reset_index(drop=True)
    log_step(f"engineering features: train_rows={len(train_frame)}, test_rows={len(test_frame)}")
    train_features = engineer_features(train_frame)
    test_features = engineer_features(test_frame)

    log_step("training ensemble")
    model = TriageEnsemble(config)
    result = model.fit(train_features, test_features)

    log_step("writing artifacts")
    submission = pd.DataFrame(
        {
            "patient_id": test_features["patient_id"],
            "triage_acuity": result.test_predictions.astype(int),
        }
    )
    submission.to_csv(artifacts_dir / "submission.csv", index=False)
    np.save(artifacts_dir / "oof_probabilities.npy", result.oof_probabilities)
    np.save(artifacts_dir / "test_probabilities.npy", result.test_probabilities)

    oof_frame = train_features[["patient_id", "triage_acuity", "chief_complaint_raw"]].copy()
    oof_frame["predicted_acuity"] = result.oof_predictions.astype(int)
    oof_frame["confidence"] = result.oof_case_review["confidence"]
    oof_frame["margin"] = result.oof_case_review["margin"]
    oof_frame["needs_manual_review"] = result.oof_case_review["needs_manual_review"]
    oof_frame["undertriaged"] = result.oof_case_review["undertriaged"]
    oof_frame["blend_route"] = result.oof_case_review["blend_route"]
    oof_frame["lookup_source"] = result.oof_case_review["lookup_source"]
    oof_frame["lookup_support_count"] = result.oof_case_review["lookup_support_count"]
    oof_frame["lookup_confidence"] = result.oof_case_review["lookup_confidence"]
    oof_frame.to_csv(artifacts_dir / "oof_predictions.csv", index=False)

    group_audit_input = train_features.copy()
    group_audit_input["_y_true"] = train_features["triage_acuity"].to_numpy()
    group_audit_input["_y_pred"] = result.oof_predictions
    group_metrics = compute_group_metrics(
        frame=group_audit_input,
        y_true=group_audit_input["_y_true"].to_numpy(),
        y_pred=group_audit_input["_y_pred"].to_numpy(),
        group_columns=config.artifact_group_columns,
    )
    group_metrics.to_csv(artifacts_dir / "group_metrics.csv", index=False)

    for model_name, importance_frame in result.feature_importances.items():
        importance_frame.to_csv(artifacts_dir / f"{model_name}_feature_importance.csv", index=False)

    result.meta_coefficients.to_csv(artifacts_dir / "meta_coefficients.csv", index=False)

    with (artifacts_dir / "cv_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result.cv_metrics, handle, indent=2)
    with (artifacts_dir / "base_model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result.base_model_metrics, handle, indent=2)
    with (artifacts_dir / "complaint_overlap.json").open("w", encoding="utf-8") as handle:
        json.dump(overlap_stats, handle, indent=2)

    summary_lines = [
        "# Triagegeist Run Summary",
        "",
        "## CV Metrics",
        *(f"- `{key}`: {value:.6f}" for key, value in result.cv_metrics.items()),
        "",
        "## Thresholds",
        f"- `{', '.join(f'{threshold:.4f}' for threshold in result.thresholds)}`",
        "",
        "## Complaint Overlap",
        *(f"- `{key}`: {value}" for key, value in overlap_stats.items()),
        "",
        "## Artifacts",
        "- `submission.csv`",
        "- `oof_probabilities.npy`",
        "- `test_probabilities.npy`",
        "- `oof_predictions.csv`",
        "- `group_metrics.csv`",
        "- `catboost_feature_importance.csv`",
        "- `meta_coefficients.csv`",
        "- `cv_metrics.json`",
        "- `base_model_metrics.json`",
        "- `complaint_overlap.json`",
    ]
    if "lightgbm" in result.feature_importances:
        summary_lines.insert(summary_lines.index("- `meta_coefficients.csv`"), "- `lightgbm_feature_importance.csv`")
    if args.train_rows or args.test_rows:
        summary_lines.extend(
            [
                "",
                "## Smoke Configuration",
                f"- `train_rows`: {args.train_rows}",
                f"- `test_rows`: {args.test_rows}",
            ]
        )
    (artifacts_dir / "run_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print("CV metrics")
    for key, value in result.cv_metrics.items():
        print(f"  {key}: {value:.6f}")
    print(f"Total elapsed: {perf_counter() - run_start:.1f}s")
    print(f"Wrote artifacts to {artifacts_dir}")


def build_complaint_overlap_stats(train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> dict[str, float | int]:
    train_exact = train_frame["chief_complaint_raw"].map(canonicalize_complaint)
    test_exact = test_frame["chief_complaint_raw"].map(canonicalize_complaint)
    train_base = train_frame["chief_complaint_raw"].map(extract_base_condition)
    test_base = test_frame["chief_complaint_raw"].map(extract_base_condition)
    train_family = train_frame["chief_complaint_raw"].map(extract_condition_family)
    test_family = test_frame["chief_complaint_raw"].map(extract_condition_family)

    train_exact_set = set(train_exact)
    test_exact_set = set(test_exact)
    train_base_set = set(train_base)
    test_base_set = set(test_base)
    train_family_set = set(train_family)
    test_family_set = set(test_family)

    deterministic_exact = (
        train_frame.assign(_exact=train_exact)
        .groupby("_exact")["triage_acuity"]
        .nunique()
        .eq(1)
    )
    deterministic_exact_coverage = (
        train_frame.assign(_exact=train_exact)
        .merge(deterministic_exact.rename("is_deterministic"), left_on="_exact", right_index=True, how="left")
        ["is_deterministic"]
        .fillna(False)
        .mean()
    )

    return {
        "train_unique_exact_complaints": len(train_exact_set),
        "test_unique_exact_complaints": len(test_exact_set),
        "test_unseen_exact_rows": int((~test_exact.isin(train_exact_set)).sum()),
        "test_unseen_exact_rate": float((~test_exact.isin(train_exact_set)).mean()),
        "test_unseen_base_rows": int((~test_base.isin(train_base_set)).sum()),
        "test_unseen_base_rate": float((~test_base.isin(train_base_set)).mean()),
        "test_unseen_family_rows": int((~test_family.isin(train_family_set)).sum()),
        "test_unseen_family_rate": float((~test_family.isin(train_family_set)).mean()),
        "train_deterministic_exact_row_coverage": float(deterministic_exact_coverage),
    }


def log_step(message: str) -> None:
    print(f"[run_competitive_pipeline] {message}", flush=True)


if __name__ == "__main__":
    main()
