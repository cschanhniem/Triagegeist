from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "triagegeist_submission_notebook.ipynb"

SOURCE_FILES = [
    ROOT / "src" / "triagegeist" / "__init__.py",
    ROOT / "src" / "triagegeist" / "config.py",
    ROOT / "src" / "triagegeist" / "data.py",
    ROOT / "src" / "triagegeist" / "features.py",
    ROOT / "src" / "triagegeist" / "metrics.py",
    ROOT / "src" / "triagegeist" / "modeling.py",
    ROOT / "src" / "triagegeist" / "text.py",
    ROOT / "scripts" / "run_competitive_pipeline.py",
    ROOT / "scripts" / "build_competition_writeup.py",
]


def markdown_cell(text: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def load_runtime_files() -> dict[str, str]:
    runtime_files: dict[str, str] = {}
    for path in SOURCE_FILES:
        rel_path = path.relative_to(ROOT)
        runtime_files[str(rel_path)] = path.read_text(encoding="utf-8")
    return runtime_files


def build_notebook() -> dict[str, object]:
    runtime_files_json = json.dumps(load_runtime_files(), ensure_ascii=False, indent=2)
    required_files_json = json.dumps(
        [
            "train.csv",
            "test.csv",
            "chief_complaints.csv",
            "patient_history.csv",
            "sample_submission.csv",
        ]
    )

    cells = [
        markdown_cell(
            """# Triagegeist Kaggle Submission Notebook

## Clinical Problem Statement
This notebook addresses one concrete emergency-triage task: predicting `triage_acuity` from intake-time information only. The intended use is decision support for clinicians at the front door of the emergency department, with particular attention to avoiding undertriage.

## Data Disclosure
- Dataset used: the public Kaggle dataset `adrininfantesromero/triagegeist-data`, which contains the synthetic Triagegeist benchmark tables used in this submission.
- Files used: `train.csv`, `test.csv`, `chief_complaints.csv`, `patient_history.csv`, and `sample_submission.csv`.
- No external datasets, private clinical data, or external language-model checkpoints are used in this submission.
- This notebook uses only the public Kaggle-hosted dataset attached at runtime and does not require credentialed or restricted-access data.
- Post-triage columns such as `disposition` and `ed_los_hours` are excluded from modeling.

## Notebook Scope
This notebook is a thin Kaggle runner for the maintained `Triagegeist` package. It does four things:

1. Finds the attached competition dataset.
2. Reconstructs the current package and runner scripts under `/kaggle/working`.
3. Trains the validated submission pipeline.
4. Writes `submission.csv` plus the neutral audit reports.

## Reproducibility Notes
- Submission configuration: `2` folds, seed `42`
- The notebook runs end to end without relying on hidden local files.
- Outputs include `submission.csv`, CV metrics, and audit reports.

## Limitations
- This is a synthetic dataset and should not be treated as direct evidence of deployment readiness.
- The benchmark has unusually high complaint overlap, so the notebook explicitly audits overlap-driven behavior rather than hiding it.

Attach the Triagegeist competition data before running the notebook.
Preferred Kaggle dataset attachment:
`adrininfantesromero/triagegeist-data`

Expected mounted layout:
`/kaggle/input/triagegeist-data/triagegeist-data/{train.csv,test.csv,chief_complaints.csv,patient_history.csv,sample_submission.csv}`
"""
        ),
        code_cell(
            f"""from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

FOLDS = 2
SEED = 42
ARTIFACTS_DIR = Path("/kaggle/working/triagegeist_submission")
RUNTIME_ROOT = Path("/kaggle/working/triagegeist_runtime")
REQUIRED_FILES = {required_files_json}


def has_required_files(path: Path) -> bool:
    return path.is_dir() and all((path / name).exists() for name in REQUIRED_FILES)


def iter_candidate_dirs(root: Path, max_depth: int = 3):
    frontier = [root]
    seen: set[Path] = set()
    for depth in range(max_depth + 1):
        next_frontier: list[Path] = []
        for path in frontier:
            if path in seen or not path.exists() or not path.is_dir():
                continue
            seen.add(path)
            yield path
            if depth == max_depth:
                continue
            for child in path.iterdir():
                if child.is_dir():
                    next_frontier.append(child)
        frontier = next_frontier


def find_data_dir() -> Path:
    preferred = [
        Path("/kaggle/input/triagegeist-data/triagegeist-data"),
        Path("/kaggle/input/triagegeist-data"),
        Path("/kaggle/input/triagegeist"),
        Path("/kaggle/input/competitions/triagegeist"),
        Path.cwd() / "data",
        Path.cwd().parent / "data",
        Path.cwd().parent.parent / "data",
    ]
    for candidate in preferred:
        if has_required_files(candidate):
            return candidate

    search_roots = [
        Path("/kaggle/input"),
        Path("/kaggle/input/competitions"),
        Path.cwd(),
        Path.cwd().parent,
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for candidate in iter_candidate_dirs(root, max_depth=3):
            if has_required_files(candidate):
                return candidate
    raise FileNotFoundError(
        "Could not find the Triagegeist competition files. "
        "Attach the Kaggle dataset `adrininfantesromero/triagegeist-data` and make sure one directory contains: "
        + ", ".join(REQUIRED_FILES)
    )


DATA_DIR = find_data_dir()
print(f"Using data directory: {{DATA_DIR}}")
print(f"Artifacts will be written to: {{ARTIFACTS_DIR}}")
"""
        ),
        code_cell(
            f"""RUNTIME_FILES = {runtime_files_json}

if RUNTIME_ROOT.exists():
    shutil.rmtree(RUNTIME_ROOT)
RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)

for relative_path, content in RUNTIME_FILES.items():
    output_path = RUNTIME_ROOT / relative_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")

sys.path.insert(0, str(RUNTIME_ROOT / "src"))
print(f"Materialized runtime package under: {{RUNTIME_ROOT}}")
print("Files:")
for relative_path in sorted(RUNTIME_FILES):
    print(" -", relative_path)
"""
        ),
        code_cell(
            """RUNNER = RUNTIME_ROOT / "scripts" / "run_competitive_pipeline.py"
WRITEUP = RUNTIME_ROOT / "scripts" / "build_competition_writeup.py"

if ARTIFACTS_DIR.exists():
    shutil.rmtree(ARTIFACTS_DIR)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

run_command = [
    sys.executable,
    str(RUNNER),
    "--data-dir",
    str(DATA_DIR),
    "--folds",
    str(FOLDS),
    "--seed",
    str(SEED),
    "--artifacts-dir",
    str(ARTIFACTS_DIR),
]
print("Running:", " ".join(run_command))
subprocess.run(run_command, check=True)

writeup_command = [
    sys.executable,
    str(WRITEUP),
    "--artifacts-dir",
    str(ARTIFACTS_DIR),
]
print("Running:", " ".join(writeup_command))
subprocess.run(writeup_command, check=True)

shutil.copy2(ARTIFACTS_DIR / "submission.csv", Path("/kaggle/working/submission.csv"))
print("Copied /kaggle/working/submission.csv")
"""
        ),
        code_cell(
            """import json
import pandas as pd

cv_metrics = json.loads((ARTIFACTS_DIR / "cv_metrics.json").read_text(encoding="utf-8"))
submission = pd.read_csv(ARTIFACTS_DIR / "submission.csv")

print("CV metrics")
for key, value in cv_metrics.items():
    print(f"  {key}: {value:.6f}")

print()
print("Submission head")
display(submission.head(10))

print()
print("Artifacts")
for path in sorted(ARTIFACTS_DIR.iterdir()):
    print(" -", path.name)
"""
        ),
        code_cell(
            """from IPython.display import Markdown, display

display(Markdown((ARTIFACTS_DIR / "run_summary.md").read_text(encoding="utf-8")))
display(Markdown((ARTIFACTS_DIR / "competition_writeup.md").read_text(encoding="utf-8")))
display(Markdown((ARTIFACTS_DIR / "generalization_audit.md").read_text(encoding="utf-8")))
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
            "kaggle": {
                "accelerator": "none",
                "isGpuEnabled": False,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
