from __future__ import annotations

from dataclasses import dataclass, field


TARGET_COLUMN = "triage_acuity"
ID_COLUMN = "patient_id"
LEAKAGE_COLUMNS = ("disposition", "ed_los_hours")

CATEGORICAL_COLUMNS = (
    "site_id",
    "triage_nurse_id",
    "arrival_mode",
    "arrival_day",
    "arrival_month",
    "arrival_season",
    "shift",
    "age_group",
    "sex",
    "language",
    "insurance_type",
    "transport_origin",
    "pain_location",
    "mental_status_triage",
    "chief_complaint_system",
    "complaint_family",
)

GROUP_AUDIT_COLUMNS = (
    "sex",
    "age_group",
    "language",
    "insurance_type",
    "arrival_mode",
    "site_id",
)

TEXT_COLUMN = "chief_complaint_raw"


@dataclass(slots=True)
class EnsembleConfig:
    random_state: int = 42
    n_folds: int = 5
    class_labels: tuple[int, ...] = (1, 2, 3, 4, 5)
    meta_C: float = 0.3
    use_lightgbm: bool = False
    use_family_memory: bool = False
    use_exact_ambiguous_specialist: bool = True
    catboost_iterations: int = 300
    catboost_depth: int = 7
    catboost_learning_rate: float = 0.05
    lightgbm_estimators: int = 500
    lightgbm_learning_rate: float = 0.05
    lightgbm_num_leaves: int = 63
    lightgbm_max_depth: int = 8
    lightgbm_subsample: float = 0.9
    lightgbm_colsample_bytree: float = 0.8
    word_tfidf_max_features: int = 40000
    char_tfidf_max_features: int = 50000
    text_logistic_C: float = 4.0
    urgent_cutoff: int = 2
    low_confidence_threshold: float = 0.55
    low_margin_threshold: float = 0.18
    complaint_memory_exact_confidence: float = 0.98
    complaint_memory_base_confidence: float = 0.95
    complaint_memory_override_confidence: float = 0.999999
    complaint_memory_min_count: int = 2
    blend_search_units: int = 20
    catboost_max_blend_weight: float = 0.8
    complaint_memory_max_blend_weight: float = 0.7
    family_memory_max_blend_weight: float = 0.3
    blend_undertriage_penalty: float = 0.10
    route_min_rows: int = 200
    route_min_gain: float = 0.0001
    exact_ambiguous_specialist_min_rows: int = 100
    exact_ambiguous_specialist_min_gain: float = 0.0001
    exact_ambiguous_specialist_iterations: int = 200
    exact_ambiguous_specialist_depth: int = 4
    exact_ambiguous_specialist_learning_rate: float = 0.05
    progress_log: bool = True
    artifact_group_columns: tuple[str, ...] = field(default_factory=lambda: GROUP_AUDIT_COLUMNS)
