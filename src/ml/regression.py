"""Regression on an existing prepared holdout; no splitting or preprocessing fitting."""
from dataclasses import dataclass, field
from time import perf_counter
import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.ml.preprocessing import ConfigurationError, PreparedData, PreprocessingConfig

MODEL_NAMES = ('Linear Regression', 'Ridge Regression', 'Decision Tree Regressor',
               'Random Forest Regressor', 'K-Nearest Neighbors Regressor')


@dataclass
class RegressionResult:
    name: str
    status: str = 'failed'
    error: str | None = None
    metrics: dict = field(default_factory=dict)
    metric_reasons: dict = field(default_factory=dict)
    training_seconds: float | None = None
    prediction_seconds: float | None = None
    actual: np.ndarray | None = None
    predictions: np.ndarray | None = None
    residuals: np.ndarray | None = None
    notices: list[str] = field(default_factory=list)
    pipeline: Pipeline | None = None


@dataclass
class RegressionRun:
    config: PreprocessingConfig
    train_positions: np.ndarray
    test_positions: np.ndarray
    results: list[RegressionResult]


def make_regressor(name, seed, training_rows):
    factories = {
        'Linear Regression': lambda: LinearRegression(n_jobs=1),
        'Ridge Regression': lambda: Ridge(alpha=1.0, solver='lsqr'),
        'Decision Tree Regressor': lambda: DecisionTreeRegressor(random_state=seed),
        'Random Forest Regressor': lambda: RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1),
        'K-Nearest Neighbors Regressor': lambda: KNeighborsRegressor(n_neighbors=min(5, training_rows), n_jobs=1),
    }
    return factories[name]()


def evaluate_regression(actual, predictions):
    """Do not drop invalid rows or replace undefined R² with a synthetic finite score."""
    metrics = dict.fromkeys(('MAE', 'MSE', 'RMSE', 'R²'))
    reasons = {}
    try:
        actual, predictions = np.asarray(actual, dtype=float), np.asarray(predictions, dtype=float)
        if actual.ndim != 1 or predictions.ndim != 1 or actual.shape != predictions.shape or not actual.size:
            raise ValueError('Expected nonempty, equally sized one-dimensional actual and predicted values.')
        if not np.isfinite(actual).all() or not np.isfinite(predictions).all():
            raise ValueError('Actual or predicted values contain missing or infinite values; no rows were omitted.')
    except (ValueError, TypeError) as exc:
        return metrics, {key: str(exc) for key in metrics}
    functions = {'MAE': mean_absolute_error, 'MSE': mean_squared_error,
                 'RMSE': lambda y,p: np.sqrt(mean_squared_error(y,p)),
                 'R²': lambda y,p: r2_score(y,p,force_finite=False)}
    for name, function in functions.items():
        if name == 'R²' and (len(actual) < 2 or np.all(actual == actual[0])):
            reasons[name] = 'R² requires at least two test rows and variation in the actual test targets.'
            continue
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                value = float(function(actual, predictions))
            if not np.isfinite(value):
                raise ValueError('The calculated metric is not finite.')
            metrics[name] = value
        except (ValueError, FloatingPointError, OverflowError) as exc:
            reasons[name] = f'Metric unavailable: {exc}'
    return metrics, reasons


def run_regression(prepared: PreparedData, selected, on_progress=None) -> RegressionRun:
    selected = tuple(selected)
    if prepared.config.problem != 'regression':
        raise ConfigurationError('Regression training requires a regression experiment.')
    if not selected or len(set(selected)) != len(selected) or any(name not in MODEL_NAMES for name in selected):
        raise ConfigurationError('Select one or more distinct supported regression models.')
    results = []
    for name in selected:
        result = RegressionResult(name=name)
        try:
            model = make_regressor(name, prepared.config.random_seed, len(prepared.y_train))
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
            finally:
                result.prediction_seconds = perf_counter() - start
            result.actual = prepared.y_test.to_numpy(dtype=float, copy=True)
            result.predictions = np.asarray(predictions, dtype=float)
            if result.predictions.shape != result.actual.shape:
                raise ValueError('Model predictions do not match the held-out target shape.')
            result.metrics, result.metric_reasons = evaluate_regression(result.actual, result.predictions)
            with np.errstate(over='ignore', invalid='ignore'):
                result.residuals = result.actual - result.predictions
            if not np.isfinite(result.residuals).all():
                result.notices.append('Some residuals are nonfinite. Plots omit them and disclose the omitted count.')
            if not np.isfinite(result.predictions).all():
                raise ValueError('Model produced nonfinite predictions. Metrics are unavailable; no rows were silently dropped.')
            result.pipeline = Pipeline([('preprocessing', prepared.preprocessor), ('regressor', model)])
            result.status = 'succeeded'
        except Exception as exc:
            result.error = f'{type(exc).__name__}: {exc}'
        results.append(result)
        if on_progress is not None:
            on_progress(len(results), len(selected), result)
    return RegressionRun(prepared.config, prepared.train_positions.copy(), prepared.test_positions.copy(), results)
