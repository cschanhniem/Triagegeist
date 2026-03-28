from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from itertools import combinations_with_replacement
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

from triagegeist import compute_classification_metrics
from triagegeist.metrics import apply_ordinal_thresholds, optimize_ordinal_thresholds


@dataclass(slots=True)
class RunArtifact:
    name: str
    path: Path
    oof_frame: pd.DataFrame
    oof_probabilities: np.ndarray
    test_probabilities: np.ndarray
    submission_frame: pd.DataFrame


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blend saved Triagegeist run artifacts.")
    parser.add_argument("--run-dir", action="append", required=True, help="Artifact directory from a prior run.")
    parser.add_argument("--artifacts-dir", required=True, help="Output directory for the blended run.")
    parser.add_argument("--blend-search-units", type=int, default=20)
    parser.add_argument("--undertriage-penalty", type=float, default=0.10)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    output_dir = Path(args.artifacts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = [_load_run(Path(run_dir)) for run_dir in args.run_dir]
    _validate_alignment(runs)

    y_true = runs[0].oof_frame["triage_acuity"].to_numpy()
    weights, argmax_metrics, thresholds, threshold_metrics = _search_weights(
        runs=runs,
        y_true=y_true,
        blend_search_units=args.blend_search_units,
        undertriage_penalty=args.undertriage_penalty,
    )

    oof_probabilities = _weighted_average([run.oof_probabilities for run in runs], weights)
    test_probabilities = _weighted_average([run.test_probabilities for run in runs], weights)

    argmax_predictions = np.argmax(oof_probabilities, axis=1) + 1
    threshold_predictions = apply_ordinal_thresholds(oof_probabilities, thresholds)
    argmax_score = _selection_score(argmax_metrics, args.undertriage_penalty)
    threshold_score = _selection_score(threshold_metrics, args.undertriage_penalty)

    if argmax_score >= threshold_score:
        final_oof_predictions = argmax_predictions
        final_test_predictions = np.argmax(test_probabilities, axis=1) + 1
        final_metrics = argmax_metrics
        prediction_strategy = "argmax"
    else:
        final_oof_predictions = threshold_predictions
        final_test_predictions = apply_ordinal_thresholds(test_probabilities, thresholds)
        final_metrics = threshold_metrics
        prediction_strategy = "thresholds"

    submission = runs[0].submission_frame.copy()
    submission["triage_acuity"] = final_test_predictions.astype(int)
    submission.to_csv(output_dir / "submission.csv", index=False)

    oof_frame = runs[0].oof_frame[["patient_id", "triage_acuity"]].copy()
    oof_frame["predicted_acuity"] = final_oof_predictions.astype(int)
    oof_frame.to_csv(output_dir / "oof_predictions.csv", index=False)

    np.save(output_dir / "oof_probabilities.npy", oof_probabilities)
    np.save(output_dir / "test_probabilities.npy", test_probabilities)

    weight_rows = [{"run_name": run.name, "weight": float(weight)} for run, weight in zip(runs, weights)]
    pd.DataFrame(weight_rows).to_csv(output_dir / "blend_weights.csv", index=False)

    strategy_rows = [
        {
            "prediction_strategy": prediction_strategy,
            "argmax_qwk": float(argmax_metrics["quadratic_weighted_kappa"]),
            "argmax_undertriage": float(argmax_metrics["undertriage_rate"]),
            "threshold_qwk": float(threshold_metrics["quadratic_weighted_kappa"]),
            "threshold_undertriage": float(threshold_metrics["undertriage_rate"]),
        }
    ]
    pd.DataFrame(strategy_rows).to_csv(output_dir / "blend_strategy.csv", index=False)

    with (output_dir / "cv_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(final_metrics, handle, indent=2)
    with (output_dir / "thresholds.json").open("w", encoding="utf-8") as handle:
        json.dump({"thresholds": [float(value) for value in thresholds]}, handle, indent=2)

    summary_lines = [
        "# Blended Triagegeist Run",
        "",
        "## Input Runs",
        *(f"- `{run.name}` from `{run.path}`" for run in runs),
        "",
        "## Weights",
        *(f"- `{run.name}`: `{weight:.3f}`" for run, weight in zip(runs, weights)),
        "",
        "## Prediction Strategy",
        f"- `{prediction_strategy}`",
        "",
        "## CV Metrics",
        *(f"- `{key}`: {value:.6f}" for key, value in final_metrics.items()),
        "",
        "## Thresholds",
        f"- `{', '.join(f'{value:.4f}' for value in thresholds)}`",
        "",
        "## Artifacts",
        "- `submission.csv`",
        "- `oof_predictions.csv`",
        "- `oof_probabilities.npy`",
        "- `test_probabilities.npy`",
        "- `blend_weights.csv`",
        "- `blend_strategy.csv`",
        "- `cv_metrics.json`",
        "- `thresholds.json`",
    ]
    (output_dir / "run_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print("Blended CV metrics")
    for key, value in final_metrics.items():
        print(f"  {key}: {value:.6f}")
    print(f"Wrote blended artifacts to {output_dir}")


def _load_run(path: Path) -> RunArtifact:
    return RunArtifact(
        name=path.name,
        path=path,
        oof_frame=pd.read_csv(path / "oof_predictions.csv"),
        oof_probabilities=np.load(path / "oof_probabilities.npy"),
        test_probabilities=np.load(path / "test_probabilities.npy"),
        submission_frame=pd.read_csv(path / "submission.csv"),
    )


def _validate_alignment(runs: list[RunArtifact]) -> None:
    reference_oof_ids = runs[0].oof_frame["patient_id"].tolist()
    reference_test_ids = runs[0].submission_frame["patient_id"].tolist()
    for run in runs[1:]:
        if run.oof_frame["patient_id"].tolist() != reference_oof_ids:
            raise ValueError(f"OOF patient_id order mismatch for {run.name}")
        if run.submission_frame["patient_id"].tolist() != reference_test_ids:
            raise ValueError(f"Test patient_id order mismatch for {run.name}")


def _weight_compositions(total_units: int, n_parts: int) -> list[np.ndarray]:
    compositions: list[np.ndarray] = []
    for cuts in combinations_with_replacement(range(n_parts), total_units):
        units = np.zeros(n_parts, dtype=int)
        for cut in cuts:
            units[cut] += 1
        compositions.append(units)
    return compositions


def _weighted_average(probability_blocks: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    ensemble = np.zeros_like(probability_blocks[0], dtype=float)
    for weight, block in zip(weights, probability_blocks):
        if weight == 0:
            continue
        ensemble += weight * block
    ensemble = np.clip(ensemble, 1e-6, 1 - 1e-6)
    return ensemble / ensemble.sum(axis=1, keepdims=True)


def _selection_score(metrics: dict[str, float], undertriage_penalty: float) -> float:
    return float(metrics["quadratic_weighted_kappa"]) - undertriage_penalty * float(metrics["undertriage_rate"])


def _search_weights(
    runs: list[RunArtifact],
    y_true: np.ndarray,
    blend_search_units: int,
    undertriage_penalty: float,
) -> tuple[np.ndarray, dict[str, float], np.ndarray, dict[str, float]]:
    probability_blocks = [run.oof_probabilities for run in runs]
    best_weights: np.ndarray | None = None
    best_argmax_metrics: dict[str, float] | None = None
    best_thresholds: np.ndarray | None = None
    best_threshold_metrics: dict[str, float] | None = None
    best_score = -np.inf

    for units in _weight_compositions(total_units=blend_search_units, n_parts=len(runs)):
        weights = units.astype(float) / float(blend_search_units)
        oof_probabilities = _weighted_average(probability_blocks, weights)
        argmax_predictions = np.argmax(oof_probabilities, axis=1) + 1
        argmax_metrics = compute_classification_metrics(y_true, argmax_predictions)
        thresholds = optimize_ordinal_thresholds(oof_probabilities, y_true)
        threshold_predictions = apply_ordinal_thresholds(oof_probabilities, thresholds)
        threshold_metrics = compute_classification_metrics(y_true, threshold_predictions)

        argmax_score = _selection_score(argmax_metrics, undertriage_penalty)
        threshold_score = _selection_score(threshold_metrics, undertriage_penalty)
        selection_score = max(argmax_score, threshold_score)
        selection_metrics = argmax_metrics if argmax_score >= threshold_score else threshold_metrics

        if selection_score > best_score:
            best_score = selection_score
            best_weights = weights.copy()
            best_argmax_metrics = argmax_metrics
            best_thresholds = thresholds
            best_threshold_metrics = threshold_metrics
            continue

        if np.isclose(selection_score, best_score):
            current_qwk = float(selection_metrics["quadratic_weighted_kappa"])
            best_qwk = max(
                float(best_argmax_metrics["quadratic_weighted_kappa"]),
                float(best_threshold_metrics["quadratic_weighted_kappa"]),
            )
            current_undertriage = float(selection_metrics["undertriage_rate"])
            best_undertriage = min(
                float(best_argmax_metrics["undertriage_rate"]),
                float(best_threshold_metrics["undertriage_rate"]),
            )
            if current_qwk > best_qwk or (np.isclose(current_qwk, best_qwk) and current_undertriage < best_undertriage):
                best_weights = weights.copy()
                best_argmax_metrics = argmax_metrics
                best_thresholds = thresholds
                best_threshold_metrics = threshold_metrics

    if best_weights is None or best_argmax_metrics is None or best_thresholds is None or best_threshold_metrics is None:
        raise RuntimeError("Failed to find a blended run weighting")
    return best_weights, best_argmax_metrics, best_thresholds, best_threshold_metrics


if __name__ == "__main__":
    main()
