from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import CATEGORICAL_COLUMNS, TEXT_COLUMN
from .text import canonicalize_complaint, extract_base_condition, extract_condition_family


SEVERE_PATTERN = re.compile(r"\b(?:severe|massive|worst|acute)\b", flags=re.IGNORECASE)
MODERATE_PATTERN = re.compile(r"\b(?:moderate|worsening|significant)\b", flags=re.IGNORECASE)
MILD_PATTERN = re.compile(r"\b(?:mild|minor|routine|refill|advice|question|review)\b", flags=re.IGNORECASE)
RED_FLAG_PATTERN = re.compile(
    r"shock|arrest|resuscitat|stroke|stemi|seizure|syncope|unresponsive|shortness of breath|chest pain",
    flags=re.IGNORECASE,
)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()

    text = df[TEXT_COLUMN].fillna("")
    df[TEXT_COLUMN] = text
    df["complaint_canonical"] = text.map(canonicalize_complaint)
    df["base_condition"] = text.map(extract_base_condition)
    df["complaint_family"] = text.map(extract_condition_family)

    history_columns = [column for column in df.columns if column.startswith("hx_")]
    for column in history_columns:
        df[column] = df[column].fillna(0).astype(np.int8)

    vital_columns = [
        "systolic_bp",
        "diastolic_bp",
        "mean_arterial_pressure",
        "pulse_pressure",
        "heart_rate",
        "respiratory_rate",
        "temperature_c",
        "spo2",
        "shock_index",
    ]
    for column in vital_columns:
        df[f"{column}_missing"] = df[column].isna().astype(np.int8)

    df["vitals_missing_count"] = df[[f"{column}_missing" for column in vital_columns]].sum(axis=1).astype(np.int8)
    df["pain_not_recorded"] = (df["pain_score"] == -1).astype(np.int8)
    df["pain_score_clean"] = df["pain_score"].replace(-1, np.nan)
    df["pain_high"] = (df["pain_score_clean"] >= 7).fillna(False).astype(np.int8)
    df["pain_extreme"] = (df["pain_score_clean"] >= 9).fillna(False).astype(np.int8)
    df["spo2_critical"] = (df["spo2"] < 90).fillna(False).astype(np.int8)
    df["spo2_concerning"] = ((df["spo2"] >= 90) & (df["spo2"] < 94)).fillna(False).astype(np.int8)
    df["gcs_critical"] = (df["gcs_total"] < 9).astype(np.int8)
    df["gcs_concerning"] = ((df["gcs_total"] >= 9) & (df["gcs_total"] < 13)).astype(np.int8)
    df["shock_index_high"] = (df["shock_index"] >= 1.0).fillna(False).astype(np.int8)
    df["news2_high"] = (df["news2_score"] >= 7).astype(np.int8)
    df["news2_medium"] = ((df["news2_score"] >= 5) & (df["news2_score"] < 7)).astype(np.int8)
    df["tachycardia"] = (df["heart_rate"] >= 110).astype(np.int8)
    df["bradycardia"] = (df["heart_rate"] < 50).astype(np.int8)
    df["tachypnea"] = (df["respiratory_rate"] >= 24).fillna(False).astype(np.int8)
    df["hypotension"] = (df["systolic_bp"] < 90).fillna(False).astype(np.int8)
    df["map_critical"] = (df["mean_arterial_pressure"] < 65).fillna(False).astype(np.int8)
    df["fever"] = (df["temperature_c"] >= 38.0).fillna(False).astype(np.int8)
    df["hypothermia"] = (df["temperature_c"] < 36.0).fillna(False).astype(np.int8)
    hx_dementia = _series_or_zero(df, "hx_dementia")
    hx_heart_failure = _series_or_zero(df, "hx_heart_failure")
    hx_hiv = _series_or_zero(df, "hx_hiv")
    hx_immunosuppressed = _series_or_zero(df, "hx_immunosuppressed")
    hx_malignancy = _series_or_zero(df, "hx_malignancy")

    df["frailty_index"] = (
        (df["age"] >= 75).astype(int)
        + (df["num_comorbidities"] >= 5).astype(int)
        + hx_dementia
        + hx_heart_failure
    ).clip(0, 4).astype(np.int8)
    df["immunocompromised"] = (
        hx_hiv
        | hx_immunosuppressed
        | hx_malignancy
    ).astype(np.int8)
    df["arrival_hour_sin"] = np.sin(2 * np.pi * df["arrival_hour"] / 24)
    df["arrival_hour_cos"] = np.cos(2 * np.pi * df["arrival_hour"] / 24)

    text_lower = df["complaint_canonical"]
    df["complaint_red_flag"] = text_lower.str.contains(RED_FLAG_PATTERN, na=False).astype(np.int8)
    df["complaint_severe"] = text_lower.str.contains(SEVERE_PATTERN, na=False).astype(np.int8)
    df["complaint_moderate"] = text_lower.str.contains(MODERATE_PATTERN, na=False).astype(np.int8)
    df["complaint_mild"] = text_lower.str.contains(MILD_PATTERN, na=False).astype(np.int8)
    df["complaint_length"] = text.str.len().astype(np.int16)
    df["complaint_token_count"] = text.str.split().str.len().fillna(0).astype(np.int16)

    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].astype(str)

    return df


def _series_or_zero(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return frame[column].fillna(0).astype(int)
    return pd.Series(0, index=frame.index, dtype=int)
