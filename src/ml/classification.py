"""Independent classifiers sharing one prepared, training-only holdout experiment."""
from dataclasses import dataclass, field
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.ml.preprocessing import ConfigurationError, PreparedData, PreprocessingConfig

MODEL_NAMES = ('Logistic Regression', 'Decision Tree', 'Random Forest',
               'K-Nearest Neighbors', 'Support Vector Classifier')
MAX_SVC_TRAIN_ROWS = 10_000


@dataclass
class ModelResult:
    name: str
    status: str = 'failed'
    error: str | None = None
    metrics: dict = field(default_factory=dict)
    confusion: np.ndarray | None = None
    labels: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    training_seconds: float | None = None
    prediction_seconds: float | None = None
    predictions: np.ndarray | None = None
    actual: np.ndarray | None = None
    roc_auc_reason: str | None = None
    positive_label: str | None = None
    notices: list[str] = field(default_factory=list)
    pipeline: Pipeline | None = None


@dataclass
class ClassificationRun:
    config: PreprocessingConfig
    train_positions: np.ndarray
    test_positions: np.ndarray
    results: list[ModelResult]


def make_classifier(name: str, seed: int, training_rows: int):
    """Small, reproducible default registry; no model selection uses test labels."""
    factories = {
        'Logistic Regression': lambda: LogisticRegression(max_iter=1000, random_state=seed),
        'Decision Tree': lambda: DecisionTreeClassifier(random_state=seed),
        'Random Forest': lambda: RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        'K-Nearest Neighbors': lambda: KNeighborsClassifier(n_neighbors=min(5, training_rows), n_jobs=1),
        'Support Vector Classifier': lambda: SVC(probability=True, random_state=seed, cache_size=200),
    }
    return factories[name]()


def calculate_roc_auc(actual, labels, probabilities=None):
    """Scores must be probabilities in the exact order of estimator.classes_."""
    observed = set(actual)
    if len(observed) < 2:
        return None, 'ROC-AUC requires at least two observed classes in the test split.'
    if observed != set(labels):
        return None, 'ROC-AUC is unavailable because the test split does not contain every trained class.'
    if probabilities is None:
        return None, 'This model did not provide class probabilities.'
    try:
        probabilities = np.asarray(probabilities)
        if probabilities.shape != (len(actual), len(labels)):
            return None, 'Class probability dimensions do not match the test rows and trained classes.'
        if len(labels) == 2:
            score = roc_auc_score(np.asarray(actual) == labels[1], probabilities[:, 1])
        else:
            score = roc_auc_score(actual, probabilities, labels=labels, multi_class='ovr', average='macro')
        if not np.isfinite(score):
            return None, 'ROC-AUC was not finite for this test split.'
        return float(score), None
    except ValueError as exc:
        return None, f'ROC-AUC could not be calculated: {exc}'


def evaluate_predictions(actual, predictions, labels, probabilities=None):
    """Macro metrics include all trained classes; undefined precision/recall use zero."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predictions, labels=labels, average='macro', zero_division=0)
    auc, reason = calculate_roc_auc(actual, labels, probabilities)
    metrics = {'accuracy': float(accuracy_score(actual, predictions)),
               'precision_macro': float(precision), 'recall_macro': float(recall),
               'f1_macro': float(f1), 'roc_auc': auc}
    # Prefix class keys so a real label such as "accuracy" or "macro avg" cannot
    # collide with sklearn's aggregate report entries.
    report = classification_report(actual, predictions, labels=labels,
                                   target_names=[f'Class: {label}' for label in labels],
                                   output_dict=True, zero_division=0)
    return metrics, confusion_matrix(actual, predictions, labels=labels), report, reason


def run_classification(prepared: PreparedData, selected, on_progress=None) -> ClassificationRun:
    """Fit estimators only; never split again or refit the shared preprocessor.

    Callback receives completed count, total count and the latest ModelResult.
    Results are returned to the caller for explicit session storage.
    """
    selected = tuple(selected)
    if prepared.config.problem != 'classification':
        raise ConfigurationError('Classification training requires a classification experiment.')
    if not selected or len(set(selected)) != len(selected) or any(name not in MODEL_NAMES for name in selected):
        raise ConfigurationError('Select one or more distinct supported classification models.')
    results = []
    for name in selected:
        result = ModelResult(name=name)
        try:
            if name == 'Support Vector Classifier' and len(prepared.y_train) > MAX_SVC_TRAIN_ROWS:
                raise ConfigurationError(f'SVC is limited to {MAX_SVC_TRAIN_ROWS:,} training rows to bound kernel training cost. '
                                         'Choose another model; no rows were sampled.')
            model = make_classifier(name, prepared.config.random_seed, len(prepared.y_train))
            start = perf_counter()
            try:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always')
                    model.fit(prepared.X_train, prepared.y_train)
                result.notices = list(dict.fromkeys(str(item.message) for item in captured))
            finally:
                result.training_seconds = perf_counter() - start
            start = perf_counter()
            try:
                predictions = model.predict(prepared.X_test)
                try:
                    probabilities = model.predict_proba(prepared.X_test)
                    probability_error = None
                except Exception as exc:
                    probabilities = None
                    probability_error = f'Class probabilities were unavailable: {type(exc).__name__}: {exc}'
            finally:
                result.prediction_seconds = perf_counter() - start
            result.labels = model.classes_.tolist()
            result.actual = prepared.y_test.to_numpy(copy=True)
            result.predictions = np.asarray(predictions)
            result.metrics, result.confusion, result.report, result.roc_auc_reason = evaluate_predictions(
                result.actual, result.predictions, result.labels, probabilities)
            if probability_error:
                result.roc_auc_reason = probability_error
            result.positive_label = result.labels[1] if len(result.labels) == 2 else None
            # Both steps are already fitted. This pipeline is for raw-feature inference,
            # and is deliberately NOT fitted again (which would repeat preprocessing).
            result.pipeline = Pipeline([('preprocessing', prepared.preprocessor), ('classifier', model)])
            result.status = 'succeeded'
        except Exception as exc:
            result.error = f'{type(exc).__name__}: {exc}'
        results.append(result)
        if on_progress is not None:
            on_progress(len(results), len(selected), result)
    return ClassificationRun(prepared.config, prepared.train_positions.copy(), prepared.test_positions.copy(), results)


def comparison_table(run: ClassificationRun) -> pd.DataFrame:
    return pd.DataFrame([{'Model': result.name, 'Status': result.status, **result.metrics,
                          'Training (s)': result.training_seconds, 'Prediction (s)': result.prediction_seconds}
                         for result in run.results])
