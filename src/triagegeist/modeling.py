from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.class_weight import compute_sample_weight

from .config import CATEGORICAL_COLUMNS, EnsembleConfig, ID_COLUMN, LEAKAGE_COLUMNS, TARGET_COLUMN, TEXT_COLUMN
from .metrics import apply_ordinal_thresholds, compute_classification_metrics, optimize_ordinal_thresholds


@dataclass(slots=True)
class TriageEnsembleResult:
    oof_probabilities: np.ndarray
    oof_predictions: np.ndarray
    test_probabilities: np.ndarray
    test_predictions: np.ndarray
    thresholds: np.ndarray
    cv_metrics: dict[str, float]
    base_model_metrics: dict[str, dict[str, float]]
    feature_importances: dict[str, pd.DataFrame]
    oof_case_review: pd.DataFrame
    meta_coefficients: pd.DataFrame


@dataclass(slots=True)
class BlendSelection:
    weights: np.ndarray
    selection_score: float
    quadratic_weighted_kappa: float
    undertriage_rate: float
    accuracy: float


class TriageEnsemble:
    def __init__(self, config: EnsembleConfig | None = None) -> None:
        self.config = config or EnsembleConfig()
        self.class_labels = np.array(self.config.class_labels)
        self.class_index = {int(label): index for index, label in enumerate(self.class_labels)}

    def fit(self, train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> TriageEnsembleResult:
        y = train_frame[TARGET_COLUMN].to_numpy()
        fit_start = perf_counter()
        skf = StratifiedKFold(
            n_splits=self.config.n_folds,
            shuffle=True,
            random_state=self.config.random_state,
        )

        feature_importances: dict[str, pd.DataFrame] = {}
        base_metrics: dict[str, dict[str, float]] = {}

        self._log_progress(f"fit start: train_rows={len(train_frame)}, test_rows={len(test_frame)}, folds={self.config.n_folds}")
        memory_oof, memory_test, memory_oof_info, memory_test_info = self._fit_complaint_memory(train_frame, test_frame, y, skf)
        self._log_progress("complaint memory complete")
        cat_oof, cat_test, cat_importance = self._fit_catboost(train_frame, test_frame, y, skf)
        self._log_progress("catboost complete")
        word_oof, word_test = self._fit_text_logistic(train_frame, test_frame, y, skf, analyzer="word")
        self._log_progress("word tfidf complete")
        char_oof, char_test = self._fit_text_logistic(train_frame, test_frame, y, skf, analyzer="char_wb")
        self._log_progress("char tfidf complete")

        feature_importances["catboost"] = cat_importance

        base_blocks = {
            "complaint_memory": (memory_oof, memory_test),
            "catboost": (cat_oof, cat_test),
            "word_tfidf": (word_oof, word_test),
            "char_tfidf": (char_oof, char_test),
        }
        if self.config.use_family_memory:
            family_oof, family_test = self._fit_family_memory(train_frame, test_frame, y, skf)
            self._log_progress("family memory complete")
            base_blocks["family_memory"] = (family_oof, family_test)
        if self.config.use_lightgbm:
            lgb_oof, lgb_test, lgb_importance = self._fit_lightgbm(train_frame, test_frame, y, skf)
            feature_importances["lightgbm"] = lgb_importance
            base_blocks["lightgbm"] = (lgb_oof, lgb_test)
        for model_name, (oof_probabilities, test_probabilities) in base_blocks.items():
            base_predictions = np.argmax(oof_probabilities, axis=1) + 1
            base_metrics[model_name] = compute_classification_metrics(y, base_predictions, self.config.urgent_cutoff)

        oof_blend_routes = self._build_blend_routes(memory_oof_info)
        test_blend_routes = self._build_blend_routes(memory_test_info)

        oof_meta_probabilities, test_meta_probabilities, blend_report = self._combine_probabilities(
            base_blocks=base_blocks,
            y=y,
            oof_routes=oof_blend_routes,
            test_routes=test_blend_routes,
        )
        if self.config.use_exact_ambiguous_specialist:
            specialist_oof, specialist_test = self._fit_exact_ambiguous_specialist(train_frame, test_frame, y, skf)
            oof_meta_probabilities, test_meta_probabilities, specialist_report = self._apply_exact_ambiguous_specialist(
                oof_probabilities=oof_meta_probabilities,
                test_probabilities=test_meta_probabilities,
                y=y,
                oof_routes=oof_blend_routes,
                test_routes=test_blend_routes,
                specialist_oof=specialist_oof,
                specialist_test=specialist_test,
            )
            blend_report = pd.concat([blend_report, specialist_report], ignore_index=True)
        self._log_progress("blend search complete")

        argmax_oof_predictions = np.argmax(oof_meta_probabilities, axis=1) + 1
        argmax_metrics = compute_classification_metrics(y, argmax_oof_predictions, self.config.urgent_cutoff)
        argmax_qwk = float(argmax_metrics["quadratic_weighted_kappa"])
        argmax_score = self._score_blend(argmax_metrics)

        thresholds = optimize_ordinal_thresholds(oof_meta_probabilities, y)
        threshold_oof_predictions = apply_ordinal_thresholds(oof_meta_probabilities, thresholds)
        threshold_metrics = compute_classification_metrics(y, threshold_oof_predictions, self.config.urgent_cutoff)
        threshold_qwk = float(threshold_metrics["quadratic_weighted_kappa"])
        threshold_score = self._score_blend(threshold_metrics)

        if argmax_score >= threshold_score:
            oof_predictions = argmax_oof_predictions
            test_predictions = np.argmax(test_meta_probabilities, axis=1) + 1
            blend_report = pd.concat(
                [
                    blend_report,
                    pd.DataFrame(
                        [
                            {
                                "blend_group": "prediction_strategy",
                                "feature_name": "argmax",
                                "coefficient": float(argmax_score),
                                "rule": (
                                    "selected over threshold strategy; "
                                    f"argmax_qwk={argmax_qwk:.6f}; argmax_score={argmax_score:.6f}; "
                                    f"threshold_qwk={threshold_qwk:.6f}; threshold_score={threshold_score:.6f}"
                                ),
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        else:
            oof_predictions = threshold_oof_predictions
            test_predictions = apply_ordinal_thresholds(test_meta_probabilities, thresholds)
            blend_report = pd.concat(
                [
                    blend_report,
                    pd.DataFrame(
                        [
                            {
                                "blend_group": "prediction_strategy",
                                "feature_name": "thresholds",
                                "coefficient": float(threshold_score),
                                "rule": (
                                    "selected over argmax strategy; "
                                    f"threshold_qwk={threshold_qwk:.6f}; threshold_score={threshold_score:.6f}; "
                                    f"argmax_qwk={argmax_qwk:.6f}; argmax_score={argmax_score:.6f}"
                                ),
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        test_probabilities, test_predictions, override_report = self._apply_test_time_memory_override(
            test_probabilities=test_meta_probabilities,
            test_predictions=test_predictions,
            memory_probabilities=memory_test,
            memory_info=memory_test_info,
        )
        cv_metrics = compute_classification_metrics(y, oof_predictions, self.config.urgent_cutoff)
        blend_report = pd.concat([blend_report, override_report], ignore_index=True)
        self._log_progress(
            "fit complete; "
            f"elapsed={perf_counter() - fit_start:.1f}s; "
            f"qwk={cv_metrics['quadratic_weighted_kappa']:.6f}; "
            f"undertriage={cv_metrics['undertriage_rate']:.6f}"
        )

        return TriageEnsembleResult(
            oof_probabilities=oof_meta_probabilities,
            oof_predictions=oof_predictions,
            test_probabilities=test_probabilities,
            test_predictions=test_predictions,
            thresholds=thresholds,
            cv_metrics=cv_metrics,
            base_model_metrics=base_metrics,
            feature_importances=feature_importances,
            oof_case_review=self._build_case_review(
                train_frame,
                oof_meta_probabilities,
                oof_predictions,
                memory_oof_info,
                oof_blend_routes,
            ),
            meta_coefficients=blend_report,
        )

    def _fit_complaint_memory(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        y: np.ndarray,
        skf: StratifiedKFold,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
        oof_probabilities = np.zeros((len(train_frame), len(self.class_labels)))
        oof_info_rows: list[pd.DataFrame] = []

        for fold_number, (train_index, valid_index) in enumerate(skf.split(train_frame, y), start=1):
            fold_start = perf_counter()
            self._log_progress(
                f"complaint memory fold {fold_number}/{self.config.n_folds} start: "
                f"train_rows={len(train_index)}, valid_rows={len(valid_index)}"
            )
            train_slice = train_frame.iloc[train_index]
            prior = self._class_prior(train_slice[TARGET_COLUMN].to_numpy())
            exact_lookup = self._build_complaint_lookup(train_slice, "complaint_canonical", prior)
            base_lookup = self._build_complaint_lookup(train_slice, "base_condition", prior)
            valid_probabilities, valid_info = self._lookup_complaint_probabilities(
                train_frame.iloc[valid_index],
                exact_lookup=exact_lookup,
                base_lookup=base_lookup,
                prior=prior,
            )
            oof_probabilities[valid_index] = valid_probabilities
            valid_info.index = train_frame.index[valid_index]
            oof_info_rows.append(valid_info)
            valid_predictions = np.argmax(valid_probabilities, axis=1) + 1
            self._log_progress(
                f"complaint memory fold {fold_number}/{self.config.n_folds} complete; "
                f"elapsed={perf_counter() - fold_start:.1f}s; "
                f"{self._fold_metric_summary(y[valid_index], valid_predictions)}"
            )

        full_prior = self._class_prior(train_frame[TARGET_COLUMN].to_numpy())
        full_exact_lookup = self._build_complaint_lookup(train_frame, "complaint_canonical", full_prior)
        full_base_lookup = self._build_complaint_lookup(train_frame, "base_condition", full_prior)
        test_probabilities, test_info = self._lookup_complaint_probabilities(
            test_frame,
            exact_lookup=full_exact_lookup,
            base_lookup=full_base_lookup,
            prior=full_prior,
        )

        oof_info = pd.concat(oof_info_rows).sort_index()
        test_info = test_info.reset_index(drop=True)
        return oof_probabilities, test_probabilities, oof_info, test_info

    def _fit_family_memory(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        y: np.ndarray,
        skf: StratifiedKFold,
    ) -> tuple[np.ndarray, np.ndarray]:
        oof_probabilities = np.zeros((len(train_frame), len(self.class_labels)))

        for fold_number, (train_index, valid_index) in enumerate(skf.split(train_frame, y), start=1):
            fold_start = perf_counter()
            self._log_progress(
                f"family memory fold {fold_number}/{self.config.n_folds} start: "
                f"train_rows={len(train_index)}, valid_rows={len(valid_index)}"
            )
            train_slice = train_frame.iloc[train_index]
            prior = self._class_prior(train_slice[TARGET_COLUMN].to_numpy())
            family_lookup = self._build_complaint_lookup(train_slice, "complaint_family", prior)
            valid_probabilities = self._lookup_single_key_probabilities(
                train_frame.iloc[valid_index],
                key_column="complaint_family",
                lookup=family_lookup,
                prior=prior,
            )
            oof_probabilities[valid_index] = valid_probabilities
            valid_predictions = np.argmax(valid_probabilities, axis=1) + 1
            self._log_progress(
                f"family memory fold {fold_number}/{self.config.n_folds} complete; "
                f"elapsed={perf_counter() - fold_start:.1f}s; "
                f"{self._fold_metric_summary(y[valid_index], valid_predictions)}"
            )

        full_prior = self._class_prior(train_frame[TARGET_COLUMN].to_numpy())
        full_family_lookup = self._build_complaint_lookup(train_frame, "complaint_family", full_prior)
        test_probabilities = self._lookup_single_key_probabilities(
            test_frame,
            key_column="complaint_family",
            lookup=full_family_lookup,
            prior=full_prior,
        )
        return oof_probabilities, test_probabilities

    def _structured_columns(self, frame: pd.DataFrame, include_complaint_canonical: bool = False) -> list[str]:
        excluded = {ID_COLUMN, TARGET_COLUMN, TEXT_COLUMN, "base_condition", *LEAKAGE_COLUMNS}
        if not include_complaint_canonical:
            excluded.add("complaint_canonical")
        return [column for column in frame.columns if column not in excluded]

    def _categorical_indices(
        self,
        column_names: list[str],
        extra_categorical_columns: tuple[str, ...] = (),
    ) -> list[int]:
        categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in column_names]
        for column in extra_categorical_columns:
            if column in column_names and column not in categorical_columns:
                categorical_columns.append(column)
        return [column_names.index(column) for column in categorical_columns]

    def _expand_probabilities(
        self,
        probabilities: np.ndarray,
        observed_classes: np.ndarray,
        prior: np.ndarray,
    ) -> np.ndarray:
        expanded = np.repeat(prior.reshape(1, -1), repeats=len(probabilities), axis=0)
        for class_index, class_label in enumerate(observed_classes):
            expanded[:, self.class_index[int(class_label)]] = probabilities[:, class_index]
        expanded = np.clip(expanded, 1e-6, 1 - 1e-6)
        return expanded / expanded.sum(axis=1, keepdims=True)

    def _fit_catboost(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        y: np.ndarray,
        skf: StratifiedKFold,
    ) -> tuple[np.ndarray, np.ndarray, pd.Series]:
        structured_columns = self._structured_columns(train_frame)
        categorical_indices = self._categorical_indices(structured_columns)
        oof_probabilities = np.zeros((len(train_frame), len(self.class_labels)))
        test_probabilities = np.zeros((len(test_frame), len(self.class_labels)))
        fold_importances: list[pd.Series] = []
        sample_weights = compute_sample_weight(class_weight="balanced", y=y)

        for fold_number, (train_index, valid_index) in enumerate(skf.split(train_frame, y), start=1):
            fold_start = perf_counter()
            self._log_progress(
                f"catboost fold {fold_number}/{self.config.n_folds} start: "
                f"train_rows={len(train_index)}, valid_rows={len(valid_index)}"
            )
            model = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="WKappa",
                iterations=self.config.catboost_iterations,
                depth=self.config.catboost_depth,
                learning_rate=self.config.catboost_learning_rate,
                random_seed=self.config.random_state,
                verbose=False,
            )
            model.fit(
                train_frame.iloc[train_index][structured_columns],
                y[train_index],
                sample_weight=sample_weights[train_index],
                cat_features=categorical_indices,
                eval_set=(train_frame.iloc[valid_index][structured_columns], y[valid_index]),
                use_best_model=True,
            )
            valid_probabilities = model.predict_proba(train_frame.iloc[valid_index][structured_columns])
            oof_probabilities[valid_index] = valid_probabilities
            test_probabilities += model.predict_proba(test_frame[structured_columns]) / self.config.n_folds
            fold_importances.append(pd.Series(model.get_feature_importance(), index=structured_columns))
            valid_predictions = np.argmax(valid_probabilities, axis=1) + 1
            self._log_progress(
                f"catboost fold {fold_number}/{self.config.n_folds} complete; "
                f"elapsed={perf_counter() - fold_start:.1f}s; "
                f"{self._fold_metric_summary(y[valid_index], valid_predictions)}"
            )

        return oof_probabilities, test_probabilities, self._average_importance(fold_importances)

    def _fit_lightgbm(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        y: np.ndarray,
        skf: StratifiedKFold,
    ) -> tuple[np.ndarray, np.ndarray, pd.Series]:
        structured_columns = self._structured_columns(train_frame)
        numeric_columns = [column for column in structured_columns if column not in CATEGORICAL_COLUMNS]
        oof_probabilities = np.zeros((len(train_frame), len(self.class_labels)))
        test_probabilities = np.zeros((len(test_frame), len(self.class_labels)))
        fold_importances: list[pd.Series] = []
        sample_weights = compute_sample_weight(class_weight="balanced", y=y)

        for fold_number, (train_index, valid_index) in enumerate(skf.split(train_frame, y), start=1):
            fold_start = perf_counter()
            self._log_progress(
                f"lightgbm fold {fold_number}/{self.config.n_folds} start: "
                f"train_rows={len(train_index)}, valid_rows={len(valid_index)}"
            )
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            encoded_train = encoder.fit_transform(train_frame.iloc[train_index][list(CATEGORICAL_COLUMNS)].astype(str))
            encoded_valid = encoder.transform(train_frame.iloc[valid_index][list(CATEGORICAL_COLUMNS)].astype(str))
            encoded_test = encoder.transform(test_frame[list(CATEGORICAL_COLUMNS)].astype(str))

            numeric_train = train_frame.iloc[train_index][numeric_columns].copy()
            numeric_valid = train_frame.iloc[valid_index][numeric_columns].copy()
            numeric_test = test_frame[numeric_columns].copy()
            medians = numeric_train.median()
            numeric_train = numeric_train.fillna(medians)
            numeric_valid = numeric_valid.fillna(medians)
            numeric_test = numeric_test.fillna(medians)

            x_train = np.hstack([numeric_train.to_numpy(dtype=np.float32), encoded_train.astype(np.float32)])
            x_valid = np.hstack([numeric_valid.to_numpy(dtype=np.float32), encoded_valid.astype(np.float32)])
            x_test = np.hstack([numeric_test.to_numpy(dtype=np.float32), encoded_test.astype(np.float32)])
            feature_names = numeric_columns + list(CATEGORICAL_COLUMNS)

            model = LGBMClassifier(
                objective="multiclass",
                num_class=len(self.class_labels),
                n_estimators=self.config.lightgbm_estimators,
                learning_rate=self.config.lightgbm_learning_rate,
                num_leaves=self.config.lightgbm_num_leaves,
                max_depth=self.config.lightgbm_max_depth,
                subsample=self.config.lightgbm_subsample,
                colsample_bytree=self.config.lightgbm_colsample_bytree,
                random_state=self.config.random_state,
                verbose=-1,
                n_jobs=-1,
            )
            model.fit(x_train, y[train_index] - 1, sample_weight=sample_weights[train_index])
            valid_probabilities = model.predict_proba(x_valid)
            oof_probabilities[valid_index] = valid_probabilities
            test_probabilities += model.predict_proba(x_test) / self.config.n_folds
            fold_importances.append(pd.Series(model.feature_importances_, index=feature_names))
            valid_predictions = np.argmax(valid_probabilities, axis=1) + 1
            self._log_progress(
                f"lightgbm fold {fold_number}/{self.config.n_folds} complete; "
                f"elapsed={perf_counter() - fold_start:.1f}s; "
                f"{self._fold_metric_summary(y[valid_index], valid_predictions)}"
            )

        return oof_probabilities, test_probabilities, self._average_importance(fold_importances)

    def _fit_exact_ambiguous_specialist(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        y: np.ndarray,
        skf: StratifiedKFold,
    ) -> tuple[np.ndarray, np.ndarray]:
        specialist_columns = self._structured_columns(train_frame, include_complaint_canonical=True)
        categorical_indices = self._categorical_indices(
            specialist_columns,
            extra_categorical_columns=("complaint_canonical",),
        )
        global_prior = self._class_prior(y)
        oof_probabilities = np.repeat(global_prior.reshape(1, -1), repeats=len(train_frame), axis=0)

        for fold_number, (train_index, valid_index) in enumerate(skf.split(train_frame, y), start=1):
            fold_start = perf_counter()
            self._log_progress(
                f"exact ambiguous specialist fold {fold_number}/{self.config.n_folds} start: "
                f"train_rows={len(train_index)}, valid_rows={len(valid_index)}"
            )
            train_slice = train_frame.iloc[train_index]
            valid_slice = train_frame.iloc[valid_index]
            prior = self._class_prior(y[train_index])
            exact_lookup = self._build_complaint_lookup(train_slice, "complaint_canonical", prior)
            base_lookup = self._build_complaint_lookup(train_slice, "base_condition", prior)
            _, train_info = self._lookup_complaint_probabilities(
                train_slice,
                exact_lookup=exact_lookup,
                base_lookup=base_lookup,
                prior=prior,
            )
            valid_probabilities, valid_info = self._lookup_complaint_probabilities(
                valid_slice,
                exact_lookup=exact_lookup,
                base_lookup=base_lookup,
                prior=prior,
            )
            train_mask = self._exact_ambiguous_mask(train_info)
            valid_mask = self._exact_ambiguous_mask(valid_info)

            fold_probabilities = np.repeat(prior.reshape(1, -1), repeats=len(valid_index), axis=0)
            if train_mask.sum() < self.config.exact_ambiguous_specialist_min_rows or not valid_mask.any():
                self._log_progress(
                    f"exact ambiguous specialist fold {fold_number}/{self.config.n_folds} skipped; "
                    f"eligible_train_rows={int(train_mask.sum())}; eligible_valid_rows={int(valid_mask.sum())}"
                )
                oof_probabilities[valid_index] = fold_probabilities
                continue

            y_train = y[train_index][train_mask]
            if np.unique(y_train).size < 2:
                self._log_progress(
                    f"exact ambiguous specialist fold {fold_number}/{self.config.n_folds} skipped; "
                    "specialist train slice has fewer than 2 classes"
                )
                oof_probabilities[valid_index] = fold_probabilities
                continue

            model = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="WKappa",
                iterations=self.config.exact_ambiguous_specialist_iterations,
                depth=self.config.exact_ambiguous_specialist_depth,
                learning_rate=self.config.exact_ambiguous_specialist_learning_rate,
                random_seed=self.config.random_state,
                verbose=False,
            )
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            model.fit(
                train_slice.loc[train_mask, specialist_columns],
                y_train,
                sample_weight=sample_weights,
                cat_features=categorical_indices,
            )
            specialist_probabilities = model.predict_proba(valid_slice.loc[valid_mask, specialist_columns])
            specialist_probabilities = self._expand_probabilities(specialist_probabilities, model.classes_, prior)
            fold_probabilities[valid_mask] = specialist_probabilities
            oof_probabilities[valid_index] = fold_probabilities

            specialist_predictions = np.argmax(specialist_probabilities, axis=1) + 1
            self._log_progress(
                f"exact ambiguous specialist fold {fold_number}/{self.config.n_folds} complete; "
                f"elapsed={perf_counter() - fold_start:.1f}s; "
                f"eligible_train_rows={int(train_mask.sum())}; eligible_valid_rows={int(valid_mask.sum())}; "
                f"{self._fold_metric_summary(y[valid_index][valid_mask], specialist_predictions)}"
            )

        full_prior = self._class_prior(y)
        full_exact_lookup = self._build_complaint_lookup(train_frame, "complaint_canonical", full_prior)
        full_base_lookup = self._build_complaint_lookup(train_frame, "base_condition", full_prior)
        _, train_info = self._lookup_complaint_probabilities(
            train_frame,
            exact_lookup=full_exact_lookup,
            base_lookup=full_base_lookup,
            prior=full_prior,
        )
        _, test_info = self._lookup_complaint_probabilities(
            test_frame,
            exact_lookup=full_exact_lookup,
            base_lookup=full_base_lookup,
            prior=full_prior,
        )
        train_mask = self._exact_ambiguous_mask(train_info)
        test_mask = self._exact_ambiguous_mask(test_info)
        test_probabilities = np.repeat(full_prior.reshape(1, -1), repeats=len(test_frame), axis=0)

        if train_mask.sum() >= self.config.exact_ambiguous_specialist_min_rows and test_mask.any():
            y_train = y[train_mask]
            if np.unique(y_train).size >= 2:
                model = CatBoostClassifier(
                    loss_function="MultiClass",
                    eval_metric="WKappa",
                    iterations=self.config.exact_ambiguous_specialist_iterations,
                    depth=self.config.exact_ambiguous_specialist_depth,
                    learning_rate=self.config.exact_ambiguous_specialist_learning_rate,
                    random_seed=self.config.random_state,
                    verbose=False,
                )
                sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
                model.fit(
                    train_frame.loc[train_mask, specialist_columns],
                    y_train,
                    sample_weight=sample_weights,
                    cat_features=categorical_indices,
                )
                specialist_probabilities = model.predict_proba(test_frame.loc[test_mask, specialist_columns])
                specialist_probabilities = self._expand_probabilities(specialist_probabilities, model.classes_, full_prior)
                test_probabilities[test_mask] = specialist_probabilities

        return oof_probabilities, test_probabilities

    def _fit_text_logistic(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        y: np.ndarray,
        skf: StratifiedKFold,
        analyzer: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if analyzer == "word":
            vectorizer = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=3,
                max_features=self.config.word_tfidf_max_features,
                sublinear_tf=True,
            )
        else:
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=self.config.char_tfidf_max_features,
                sublinear_tf=True,
            )
        oof_probabilities = np.zeros((len(train_frame), len(self.class_labels)))
        test_probabilities = np.zeros((len(test_frame), len(self.class_labels)))
        sample_weights = compute_sample_weight(class_weight="balanced", y=y)
        model_label = "word tfidf" if analyzer == "word" else "char tfidf"

        for fold_number, (train_index, valid_index) in enumerate(skf.split(train_frame, y), start=1):
            fold_start = perf_counter()
            self._log_progress(
                f"{model_label} fold {fold_number}/{self.config.n_folds} start: "
                f"train_rows={len(train_index)}, valid_rows={len(valid_index)}"
            )
            text_column = "complaint_canonical" if "complaint_canonical" in train_frame.columns else TEXT_COLUMN
            x_train = vectorizer.fit_transform(train_frame.iloc[train_index][text_column])
            x_valid = vectorizer.transform(train_frame.iloc[valid_index][text_column])
            x_test = vectorizer.transform(test_frame[text_column])
            model = LogisticRegression(
                C=self.config.text_logistic_C,
                max_iter=1500,
                solver="lbfgs",
                random_state=self.config.random_state,
            )
            model.fit(x_train, y[train_index], sample_weight=sample_weights[train_index])
            valid_probabilities = self._align_probabilities(model.predict_proba(x_valid), model.classes_)
            oof_probabilities[valid_index] = valid_probabilities
            test_probabilities += self._align_probabilities(model.predict_proba(x_test), model.classes_) / self.config.n_folds
            valid_predictions = np.argmax(valid_probabilities, axis=1) + 1
            self._log_progress(
                f"{model_label} fold {fold_number}/{self.config.n_folds} complete; "
                f"elapsed={perf_counter() - fold_start:.1f}s; "
                f"{self._fold_metric_summary(y[valid_index], valid_predictions)}"
            )

        return oof_probabilities, test_probabilities

    def _combine_probabilities(
        self,
        base_blocks: dict[str, tuple[np.ndarray, np.ndarray]],
        y: np.ndarray,
        oof_routes: pd.Series,
        test_routes: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        model_names = list(base_blocks.keys())
        global_selection = self._search_blend_weights(base_blocks, y)
        oof_probabilities = self._blend_probabilities(base_blocks, global_selection.weights, split_index=0)
        test_probabilities = self._blend_probabilities(base_blocks, global_selection.weights, split_index=1)
        report_rows = self._selection_report_rows(
            blend_group="global_default",
            model_names=model_names,
            selection=global_selection,
            train_rows=len(y),
            test_rows=len(test_routes),
            note="default blend before route overrides",
        )

        oof_route_values = oof_routes.to_numpy()
        test_route_values = test_routes.to_numpy()
        route_order = ["exact_deterministic", "exact_supported", "exact_ambiguous", "base_supported", "global_fallback"]
        for route_name in route_order:
            train_mask = oof_route_values == route_name
            test_mask = test_route_values == route_name
            train_rows = int(train_mask.sum())
            test_rows = int(test_mask.sum())
            if train_rows == 0 and test_rows == 0:
                continue
            if train_rows < self.config.route_min_rows:
                report_rows.append(
                    {
                        "blend_group": f"route:{route_name}",
                        "feature_name": "status",
                        "coefficient": float(train_rows),
                        "rule": (
                            "used global default; insufficient train rows for route-specific search "
                            f"(train_rows={train_rows}, test_rows={test_rows}, min_rows={self.config.route_min_rows})"
                        ),
                    }
                )
                continue

            route_selection = self._search_blend_weights(base_blocks, y, mask=train_mask)
            global_on_route = self._evaluate_blend_weights(base_blocks, y, global_selection.weights, mask=train_mask)
            score_gain = route_selection.selection_score - global_on_route.selection_score

            if score_gain <= self.config.route_min_gain:
                report_rows.append(
                    {
                        "blend_group": f"route:{route_name}",
                        "feature_name": "status",
                        "coefficient": float(score_gain),
                        "rule": (
                            "used global default; route-specific gain below floor "
                            f"(gain={score_gain:.6f}, floor={self.config.route_min_gain:.6f}, "
                            f"train_rows={train_rows}, test_rows={test_rows})"
                        ),
                    }
                )
                continue

            oof_probabilities[train_mask] = self._blend_probabilities(
                base_blocks,
                route_selection.weights,
                split_index=0,
                mask=train_mask,
            )
            if test_rows:
                test_probabilities[test_mask] = self._blend_probabilities(
                    base_blocks,
                    route_selection.weights,
                    split_index=1,
                    mask=test_mask,
                )
            report_rows.extend(
                self._selection_report_rows(
                    blend_group=f"route:{route_name}",
                    model_names=model_names,
                    selection=route_selection,
                    train_rows=train_rows,
                    test_rows=test_rows,
                    note=(
                        "applied route-specific blend; "
                        f"global_route_score={global_on_route.selection_score:.6f}; "
                        f"score_gain={score_gain:.6f}"
                    ),
                )
            )

        return oof_probabilities, test_probabilities, pd.DataFrame(report_rows)

    def _apply_test_time_memory_override(
        self,
        test_probabilities: np.ndarray,
        test_predictions: np.ndarray,
        memory_probabilities: np.ndarray,
        memory_info: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        overridden_probabilities = test_probabilities.copy()
        overridden_predictions = test_predictions.copy()

        override_mask = (
            (memory_info["lookup_source"] == "exact").to_numpy()
            & (memory_info["lookup_support_count"] >= self.config.complaint_memory_min_count).to_numpy()
            & (memory_info["lookup_confidence"] >= self.config.complaint_memory_override_confidence).to_numpy()
        )
        if override_mask.any():
            overridden_probabilities[override_mask] = memory_probabilities[override_mask]
            overridden_predictions[override_mask] = np.argmax(memory_probabilities[override_mask], axis=1) + 1

        report = pd.DataFrame(
            [
                {
                    "blend_group": "test_override",
                    "feature_name": "complaint_memory_exact_override_rows",
                    "coefficient": float(override_mask.sum()),
                    "rule": "applied only on test rows with exact complaint lookup support and deterministic training label",
                }
            ]
        )
        return overridden_probabilities, overridden_predictions, report

    def _build_case_review(
        self,
        train_frame: pd.DataFrame,
        probabilities: np.ndarray,
        predictions: np.ndarray,
        memory_info: pd.DataFrame,
        blend_routes: pd.Series,
    ) -> pd.DataFrame:
        sorted_probabilities = np.sort(probabilities, axis=1)
        confidence = sorted_probabilities[:, -1]
        margins = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
        review_flag = (confidence < self.config.low_confidence_threshold) | (margins < self.config.low_margin_threshold)
        review_frame = pd.DataFrame(
            {
                ID_COLUMN: train_frame[ID_COLUMN].to_numpy(),
                "true_acuity": train_frame[TARGET_COLUMN].to_numpy(),
                "predicted_acuity": predictions,
                "confidence": confidence,
                "margin": margins,
                "needs_manual_review": review_flag.astype(int),
                "undertriaged": (predictions > train_frame[TARGET_COLUMN].to_numpy()).astype(int),
                "blend_route": blend_routes.to_numpy(),
            }
        )
        return pd.concat([review_frame, memory_info.reset_index(drop=True)], axis=1)

    def _log_progress(self, message: str) -> None:
        if self.config.progress_log:
            print(f"[TriageEnsemble] {message}", flush=True)

    def _fold_metric_summary(self, y_true: np.ndarray, y_pred: np.ndarray) -> str:
        metrics = compute_classification_metrics(y_true, y_pred, self.config.urgent_cutoff)
        return (
            f"qwk={metrics['quadratic_weighted_kappa']:.6f}; "
            f"accuracy={metrics['accuracy']:.6f}; "
            f"undertriage={metrics['undertriage_rate']:.6f}"
        )

    def _build_blend_routes(self, memory_info: pd.DataFrame) -> pd.Series:
        lookup_source = memory_info["lookup_source"].fillna("global")
        support_count = memory_info["lookup_support_count"].fillna(0)
        confidence = memory_info["lookup_confidence"].fillna(0.0)

        routes = np.full(len(memory_info), "fallback", dtype=object)
        routes[:] = "global_fallback"
        exact_deterministic = (
            (lookup_source == "exact")
            & (support_count >= self.config.complaint_memory_min_count)
            & (confidence >= self.config.complaint_memory_override_confidence)
        )
        exact_supported = (
            (lookup_source == "exact")
            & (support_count >= self.config.complaint_memory_min_count)
            & (confidence >= self.config.complaint_memory_exact_confidence)
            & ~exact_deterministic
        )
        exact_ambiguous = (
            (lookup_source == "exact")
            & (support_count >= self.config.complaint_memory_min_count)
            & ~exact_supported
            & ~exact_deterministic
        )
        base_supported = (
            (lookup_source == "base")
            & (support_count >= self.config.complaint_memory_min_count)
            & (confidence >= self.config.complaint_memory_base_confidence)
        )

        routes[exact_deterministic.to_numpy()] = "exact_deterministic"
        routes[exact_supported.to_numpy()] = "exact_supported"
        routes[exact_ambiguous.to_numpy()] = "exact_ambiguous"
        routes[base_supported.to_numpy()] = "base_supported"
        return pd.Series(routes, index=memory_info.index, name="blend_route")

    def _exact_ambiguous_mask(self, memory_info: pd.DataFrame) -> np.ndarray:
        return (self._build_blend_routes(memory_info) == "exact_ambiguous").to_numpy()

    def _apply_exact_ambiguous_specialist(
        self,
        oof_probabilities: np.ndarray,
        test_probabilities: np.ndarray,
        y: np.ndarray,
        oof_routes: pd.Series,
        test_routes: pd.Series,
        specialist_oof: np.ndarray,
        specialist_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        oof_mask = (oof_routes == "exact_ambiguous").to_numpy()
        test_mask = (test_routes == "exact_ambiguous").to_numpy()
        train_rows = int(oof_mask.sum())
        test_rows = int(test_mask.sum())
        if train_rows < self.config.exact_ambiguous_specialist_min_rows:
            report = pd.DataFrame(
                [
                    {
                        "blend_group": "route:exact_ambiguous_specialist",
                        "feature_name": "status",
                        "coefficient": float(train_rows),
                        "rule": (
                            "used route blend; insufficient exact-ambiguous rows for specialist override "
                            f"(train_rows={train_rows}, test_rows={test_rows}, "
                            f"min_rows={self.config.exact_ambiguous_specialist_min_rows})"
                        ),
                    }
                ]
            )
            return oof_probabilities, test_probabilities, report

        current_predictions = np.argmax(oof_probabilities[oof_mask], axis=1) + 1
        specialist_predictions = np.argmax(specialist_oof[oof_mask], axis=1) + 1
        current_metrics = compute_classification_metrics(y[oof_mask], current_predictions, self.config.urgent_cutoff)
        specialist_metrics = compute_classification_metrics(y[oof_mask], specialist_predictions, self.config.urgent_cutoff)
        current_score = self._score_blend(current_metrics)
        specialist_score = self._score_blend(specialist_metrics)
        score_gain = specialist_score - current_score

        if score_gain <= self.config.exact_ambiguous_specialist_min_gain:
            report = pd.DataFrame(
                [
                    {
                        "blend_group": "route:exact_ambiguous_specialist",
                        "feature_name": "status",
                        "coefficient": float(score_gain),
                        "rule": (
                            "used route blend; specialist gain below floor "
                            f"(gain={score_gain:.6f}, floor={self.config.exact_ambiguous_specialist_min_gain:.6f}, "
                            f"route_score={current_score:.6f}, specialist_score={specialist_score:.6f}, "
                            f"train_rows={train_rows}, test_rows={test_rows})"
                        ),
                    }
                ]
            )
            return oof_probabilities, test_probabilities, report

        updated_oof = oof_probabilities.copy()
        updated_test = test_probabilities.copy()
        updated_oof[oof_mask] = specialist_oof[oof_mask]
        if test_rows:
            updated_test[test_mask] = specialist_test[test_mask]
        report = pd.DataFrame(
            [
                {
                    "blend_group": "route:exact_ambiguous_specialist",
                    "feature_name": "applied",
                    "coefficient": float(score_gain),
                    "rule": (
                        "overrode exact-ambiguous route with dedicated specialist "
                        f"(gain={score_gain:.6f}, floor={self.config.exact_ambiguous_specialist_min_gain:.6f}, "
                        f"route_qwk={current_metrics['quadratic_weighted_kappa']:.6f}, "
                        f"specialist_qwk={specialist_metrics['quadratic_weighted_kappa']:.6f}, "
                        f"route_undertriage={current_metrics['undertriage_rate']:.6f}, "
                        f"specialist_undertriage={specialist_metrics['undertriage_rate']:.6f}, "
                        f"train_rows={train_rows}, test_rows={test_rows})"
                    ),
                }
            ]
        )
        return updated_oof, updated_test, report

    def _search_blend_weights(
        self,
        base_blocks: dict[str, tuple[np.ndarray, np.ndarray]],
        y: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> BlendSelection:
        model_names = list(base_blocks.keys())
        best_selection: BlendSelection | None = None

        for units in self._weight_compositions(total_units=self.config.blend_search_units, n_parts=len(model_names)):
            weights = np.array(units, dtype=float) / float(self.config.blend_search_units)
            if self._violates_blend_guardrails(model_names, weights):
                continue
            selection = self._evaluate_blend_weights(base_blocks, y, weights, mask=mask)
            if best_selection is None:
                best_selection = selection
                continue
            if selection.selection_score > best_selection.selection_score:
                best_selection = selection
                continue
            if np.isclose(selection.selection_score, best_selection.selection_score):
                if selection.quadratic_weighted_kappa > best_selection.quadratic_weighted_kappa:
                    best_selection = selection
                    continue
                if np.isclose(selection.quadratic_weighted_kappa, best_selection.quadratic_weighted_kappa) and (
                    selection.undertriage_rate < best_selection.undertriage_rate
                ):
                    best_selection = selection

        if best_selection is None:
            raise RuntimeError("Failed to select ensemble weights")
        return best_selection

    def _evaluate_blend_weights(
        self,
        base_blocks: dict[str, tuple[np.ndarray, np.ndarray]],
        y: np.ndarray,
        weights: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> BlendSelection:
        probabilities = self._blend_probabilities(base_blocks, weights, split_index=0, mask=mask)
        y_eval = y if mask is None else y[mask]
        predictions = np.argmax(probabilities, axis=1) + 1
        metrics = compute_classification_metrics(y_eval, predictions, self.config.urgent_cutoff)
        selection_score = self._score_blend(metrics)
        return BlendSelection(
            weights=weights.copy(),
            selection_score=selection_score,
            quadratic_weighted_kappa=float(metrics["quadratic_weighted_kappa"]),
            undertriage_rate=float(metrics["undertriage_rate"]),
            accuracy=float(metrics["accuracy"]),
        )

    def _blend_probabilities(
        self,
        base_blocks: dict[str, tuple[np.ndarray, np.ndarray]],
        weights: np.ndarray,
        split_index: int,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        reference = next(iter(base_blocks.values()))[split_index]
        if mask is None:
            probabilities = np.zeros_like(reference, dtype=float)
        else:
            probabilities = np.zeros((int(mask.sum()), reference.shape[1]), dtype=float)

        for weight, model_name in zip(weights, base_blocks):
            if weight == 0:
                continue
            source = base_blocks[model_name][split_index]
            if mask is not None:
                source = source[mask]
            probabilities += weight * source

        probabilities = np.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0)
        probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        return probabilities

    def _violates_blend_guardrails(self, model_names: list[str], weights: np.ndarray) -> bool:
        if "catboost" in model_names:
            catboost_weight = weights[model_names.index("catboost")]
            if catboost_weight > self.config.catboost_max_blend_weight:
                return True
        if "complaint_memory" in model_names:
            memory_weight = weights[model_names.index("complaint_memory")]
            if memory_weight > self.config.complaint_memory_max_blend_weight:
                return True
        if "family_memory" in model_names:
            family_weight = weights[model_names.index("family_memory")]
            if family_weight > self.config.family_memory_max_blend_weight:
                return True
            if "complaint_memory" in model_names:
                memory_weight = weights[model_names.index("complaint_memory")]
                if family_weight + memory_weight > self.config.complaint_memory_max_blend_weight:
                    return True
        return False

    def _score_blend(self, metrics: dict[str, float]) -> float:
        return float(
            metrics["quadratic_weighted_kappa"]
            - self.config.blend_undertriage_penalty * metrics["undertriage_rate"]
        )

    def _selection_report_rows(
        self,
        blend_group: str,
        model_names: list[str],
        selection: BlendSelection,
        train_rows: int,
        test_rows: int,
        note: str,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        rule = (
            f"{note}; train_rows={train_rows}; test_rows={test_rows}; "
            f"selection_score={selection.selection_score:.6f}; "
            f"argmax_qwk={selection.quadratic_weighted_kappa:.6f}; "
            f"undertriage={selection.undertriage_rate:.6f}; "
            f"accuracy={selection.accuracy:.6f}"
        )
        for model_name, weight in zip(model_names, selection.weights):
            rows.append(
                {
                    "blend_group": blend_group,
                    "feature_name": model_name,
                    "coefficient": float(weight),
                    "rule": rule,
                }
            )
        return rows

    def _align_probabilities(self, probabilities: np.ndarray, model_classes: np.ndarray) -> np.ndarray:
        aligned = np.zeros((probabilities.shape[0], len(self.class_labels)))
        class_to_index = {class_label: index for index, class_label in enumerate(self.class_labels)}
        for source_index, class_label in enumerate(model_classes):
            aligned[:, class_to_index[int(class_label)]] = probabilities[:, source_index]
        return aligned

    def _class_prior(self, y: np.ndarray) -> np.ndarray:
        counts = pd.Series(y).value_counts(normalize=True).reindex(self.class_labels, fill_value=0.0)
        return counts.to_numpy(dtype=float)

    def _build_complaint_lookup(
        self,
        frame: pd.DataFrame,
        key_column: str,
        prior: np.ndarray,
        alpha: float = 0.25,
    ) -> dict[str, dict[str, float | int | np.ndarray]]:
        counts = (
            frame.groupby([key_column, TARGET_COLUMN])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=self.class_labels, fill_value=0)
        )
        support_count = counts.sum(axis=1)
        lookup: dict[str, dict[str, float | int | np.ndarray]] = {}
        for key, row in counts.iterrows():
            row_values = row.to_numpy(dtype=float)
            count = int(support_count.loc[key])
            if count == 0:
                continue
            raw_probabilities = row_values / count
            smoothed_probabilities = (row_values + alpha * prior) / (count + alpha)
            lookup[str(key)] = {
                "probabilities": smoothed_probabilities,
                "support_count": count,
                "confidence": float(raw_probabilities.max()),
            }
        return lookup

    def _lookup_complaint_probabilities(
        self,
        frame: pd.DataFrame,
        exact_lookup: dict[str, dict[str, float | int | np.ndarray]],
        base_lookup: dict[str, dict[str, float | int | np.ndarray]],
        prior: np.ndarray,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        probabilities = np.zeros((len(frame), len(self.class_labels)))
        info_rows: list[dict[str, object]] = []

        for row_index, row in enumerate(frame.itertuples(index=False)):
            complaint_key = getattr(row, "complaint_canonical")
            base_key = getattr(row, "base_condition")
            lookup_record = exact_lookup.get(complaint_key)
            source = "exact"
            if lookup_record is None:
                lookup_record = base_lookup.get(base_key)
                source = "base"
            if lookup_record is None:
                probabilities[row_index] = prior
                info_rows.append(
                    {
                        "lookup_source": "global",
                        "lookup_support_count": 0,
                        "lookup_confidence": float(prior.max()),
                    }
                )
                continue
            probabilities[row_index] = np.asarray(lookup_record["probabilities"], dtype=float)
            info_rows.append(
                {
                    "lookup_source": source,
                    "lookup_support_count": int(lookup_record["support_count"]),
                    "lookup_confidence": float(lookup_record["confidence"]),
                }
            )

        return probabilities, pd.DataFrame(info_rows)

    def _lookup_single_key_probabilities(
        self,
        frame: pd.DataFrame,
        key_column: str,
        lookup: dict[str, dict[str, float | int | np.ndarray]],
        prior: np.ndarray,
    ) -> np.ndarray:
        probabilities = np.zeros((len(frame), len(self.class_labels)))
        for row_index, row in enumerate(frame.itertuples(index=False)):
            key = getattr(row, key_column)
            record = lookup.get(str(key))
            probabilities[row_index] = prior if record is None else np.asarray(record["probabilities"], dtype=float)
        return probabilities

    def _weight_compositions(self, total_units: int, n_parts: int) -> list[tuple[int, ...]]:
        if n_parts == 1:
            return [(total_units,)]
        compositions: list[tuple[int, ...]] = []
        for first_value in range(total_units + 1):
            for tail in self._weight_compositions(total_units - first_value, n_parts - 1):
                compositions.append((first_value, *tail))
        return compositions

    def _average_importance(self, fold_importances: list[pd.Series]) -> pd.DataFrame | pd.Series:
        if not fold_importances:
            return pd.DataFrame(columns=["feature_name", "importance"])
        averaged = pd.concat(fold_importances, axis=1).fillna(0).mean(axis=1).sort_values(ascending=False)
        return averaged.rename_axis("feature_name").reset_index(name="importance")
