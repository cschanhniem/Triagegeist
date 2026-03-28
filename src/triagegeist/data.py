from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(slots=True)
class CompetitionTables:
    train: pd.DataFrame
    test: pd.DataFrame
    complaints: pd.DataFrame
    history: pd.DataFrame
    sample_submission: pd.DataFrame


def load_competition_tables(data_dir: str | Path) -> CompetitionTables:
    data_path = Path(data_dir)
    required = {
        "train": data_path / "train.csv",
        "test": data_path / "test.csv",
        "complaints": data_path / "chief_complaints.csv",
        "history": data_path / "patient_history.csv",
        "sample_submission": data_path / "sample_submission.csv",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required competition files: {missing}")
    return CompetitionTables(
        train=pd.read_csv(required["train"]),
        test=pd.read_csv(required["test"]),
        complaints=pd.read_csv(required["complaints"]),
        history=pd.read_csv(required["history"]),
        sample_submission=pd.read_csv(required["sample_submission"]),
    )


def assemble_competition_frames(tables: CompetitionTables) -> tuple[pd.DataFrame, pd.DataFrame]:
    complaint_columns = ["patient_id", "chief_complaint_raw"]
    complaints = tables.complaints[complaint_columns].copy()
    history = tables.history.copy()

    train = tables.train.merge(complaints, on="patient_id", how="left", validate="one_to_one")
    train = train.merge(history, on="patient_id", how="left", validate="one_to_one")

    test = tables.test.merge(complaints, on="patient_id", how="left", validate="one_to_one")
    test = test.merge(history, on="patient_id", how="left", validate="one_to_one")

    _validate_join_contract(train=train, test=test, sample_submission=tables.sample_submission)
    return train, test


def _validate_join_contract(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
) -> None:
    if train["patient_id"].duplicated().any():
        raise ValueError("Duplicate patient_id rows detected in train frame")
    if test["patient_id"].duplicated().any():
        raise ValueError("Duplicate patient_id rows detected in test frame")
    if len(test) != len(sample_submission):
        raise ValueError("Test row count does not match sample submission")
    if train["chief_complaint_raw"].isna().all() or test["chief_complaint_raw"].isna().all():
        raise ValueError("Chief complaint join failed")

