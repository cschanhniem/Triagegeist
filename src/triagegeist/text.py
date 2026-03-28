from __future__ import annotations

import re

import pandas as pd


def canonicalize_complaint(text: object) -> str:
    value = "" if pd.isna(text) else str(text)
    value = value.replace("，", ",").replace("–", "-").replace("—", "-")
    value = re.sub(r"\s+", " ", value.strip().lower())
    return value


def extract_base_condition(text: object) -> str:
    return re.split(r"\s*,\s*", canonicalize_complaint(text), maxsplit=1)[0]


def extract_condition_family(text: object) -> str:
    base = extract_base_condition(text)
    family = re.split(r"\s+(?:with|in known patient)\b", base, maxsplit=1)[0]
    return family.strip()
