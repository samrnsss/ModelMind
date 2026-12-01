"""Validated, leakage-safe train/test preparation shared by future model engines."""
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

MAX_ENCODED_FEATURES = 20_000


class ConfigurationError(ValueError):
    """An invalid or unsuitable experiment configuration."""


@dataclass(frozen=True)
class PreprocessingConfig:
    target: str
    features: tuple[str, ...]
    numerical: tuple[str, ...]
    problem: str = 'classification'
    test_size: float = 0.2
    random_seed: int = 42
    numerical_imputation: str = 'median'
    numerical_constant: float = 0.0
    scaling: str = 'standard'
    categorical_imputation: str = 'most_frequent'
    categorical_constant: str = '__missing__'
    missing_target: str = 'error'

    @property
    def categorical(self):
        return tuple(name for name in self.features if name not in self.numerical)


@dataclass
class PreparedData:
    config: PreprocessingConfig
    preprocessor: Pipeline
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train: object
    X_test: object
    feature_names: np.ndarray
    train_positions: np.ndarray
    test_positions: np.ndarray
    dropped_targets: int
    stratified: bool
    notices: list[str]
    classification_run: object | None = None
    regression_run: object | None = None
    insights_cache: dict = field(default_factory=dict)


def numeric_input(frame):
    """Stateless normalization inside the pipeline, also applied to future inputs."""
    values = frame.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def categorical_input(frame):
    # Normalize nullable scalars and mixed representations to strings plus np.nan.
    clean = frame.astype('string').astype(object)
    return clean.where(pd.notna(clean), np.nan).to_numpy()


def encoded_name(feature, category):
    # Length prefixes prevent ambiguous names when columns/categories contain underscores.
    value = str(category)
    return f'{len(feature)}:{feature}={len(value)}:{value}'


def validate_config(frame, config):
    if frame.empty or not frame.columns.is_unique:
        raise ConfigurationError('Use a nonempty dataset with unique column names.')
    if config.target not in frame:
        raise ConfigurationError('Select an existing target column.')
    if not config.features or len(set(config.features)) != len(config.features):
        raise ConfigurationError('Select at least one feature, without duplicates.')
    if config.target in config.features:
        raise ConfigurationError('The target cannot also be an input feature.')
    if any(name not in frame for name in config.features):
        raise ConfigurationError('A selected feature is not in the active dataset.')
    if len(set(config.numerical)) != len(config.numerical) or not set(config.numerical).issubset(config.features):
        raise ConfigurationError('Numerical assignments must be unique selected features.')
    if config.problem not in ('classification','regression'):
        raise ConfigurationError('Choose classification or regression.')
    if not isinstance(config.test_size, (int,float)) or not .05 <= config.test_size <= .5:
        raise ConfigurationError('Test size must be between 5% and 50%.')
    if isinstance(config.random_seed, bool) or not isinstance(config.random_seed, int) or not 0 <= config.random_seed <= 2**32-1:
        raise ConfigurationError('Random seed must be an integer between 0 and 4,294,967,295.')
    if config.numerical_imputation not in ('mean','median','constant'):
        raise ConfigurationError('Choose mean, median or constant numerical imputation.')
    if config.scaling not in ('standard','minmax','none'):
        raise ConfigurationError('Choose standard, minmax or no scaling.')
    if config.categorical_imputation not in ('most_frequent','constant'):
        raise ConfigurationError('Choose most-frequent or constant categorical imputation.')
    if not isinstance(config.numerical_constant, (int,float)) or not np.isfinite(config.numerical_constant):
        raise ConfigurationError('The numerical fill value must be finite.')
    if not isinstance(config.categorical_constant,str) or not config.categorical_constant.strip():
        raise ConfigurationError('Provide a nonempty categorical fill label.')
    if config.missing_target not in ('error','drop'):
        raise ConfigurationError('Choose whether to reject or drop missing targets.')
    for name in config.features:
        if pd.api.types.is_datetime64_any_dtype(frame[name].dtype) or pd.api.types.is_timedelta64_dtype(frame[name].dtype):
            raise ConfigurationError(f'Exclude datetime/duration feature {name!r}; date engineering is not supported yet.')
    for name in config.numerical:
        if not pd.api.types.is_numeric_dtype(frame[name].dtype):
            raise ConfigurationError(f'{name!r} is not stored as numeric. Assign it as categorical or exclude it.')


def build_preprocessor(config: PreprocessingConfig) -> Pipeline:
    """Return a new UNFITTED pipeline, also suitable for inclusion in future CV/model pipelines."""
    branches = []
    if config.numerical:
        steps = [('normalize', FunctionTransformer(numeric_input, feature_names_out='one-to-one')),
                 ('impute', SimpleImputer(strategy=config.numerical_imputation,
                                          fill_value=config.numerical_constant, keep_empty_features=True))]
        if config.scaling != 'none':
            steps.append(('scale', StandardScaler() if config.scaling == 'standard' else MinMaxScaler()))
        branches.append(('numeric', Pipeline(steps), list(config.numerical)))
    if config.categorical:
        steps = [('normalize', FunctionTransformer(categorical_input, feature_names_out='one-to-one')),
                 ('impute', SimpleImputer(strategy=config.categorical_imputation,
                                          fill_value=config.categorical_constant, keep_empty_features=True)),
                 ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=True,
                                          feature_name_combiner=encoded_name))]
        branches.append(('categorical', Pipeline(steps), list(config.categorical)))
    return Pipeline([('columns', ColumnTransformer(branches, remainder='drop', sparse_threshold=1.0))])


def prepare_data(frame: pd.DataFrame, config: PreprocessingConfig) -> PreparedData:
    validate_config(frame, config)
    target = frame[config.target]
    missing = target.isna()
    dropped = int(missing.sum())
    if dropped and config.missing_target == 'error':
        raise ConfigurationError(f'Target has {dropped:,} missing values. Choose "drop" explicitly or select another target.')
    positions = np.flatnonzero(~missing.to_numpy())
    y = target.iloc[positions]
    if len(y) < 3:
        raise ConfigurationError('At least three rows with an observed target are required.')
    if config.problem == 'regression':
        if not pd.api.types.is_numeric_dtype(y.dtype) or pd.api.types.is_bool_dtype(y.dtype):
            raise ConfigurationError('Regression requires a numerical, non-boolean target.')
        y = y.astype('float64')
        if not np.isfinite(y).all():
            raise ConfigurationError('Regression targets must be finite; infinite targets are not silently dropped.')
        if y.nunique() < 2:
            raise ConfigurationError('The regression target must have at least two distinct values.')
    else:
        if pd.api.types.is_numeric_dtype(y.dtype):
            numeric = y.astype('float64')
            if not np.isfinite(numeric).all() or not (numeric % 1 == 0).all():
                raise ConfigurationError('Classification requires discrete labels, not continuous or infinite numeric targets.')
        if pd.api.types.is_datetime64_any_dtype(y.dtype):
            raise ConfigurationError('Datetime targets are not supported.')
        y = y.astype(str)
        if y.nunique() < 2:
            raise ConfigurationError('Classification requires at least two target classes.')
    ntest = math.ceil(len(y)*config.test_size)
    ntrain = len(y)-ntest
    if ntrain < 2:
        raise ConfigurationError('This split leaves fewer than two training rows. Reduce the test fraction or add data.')
    notices = []
    if dropped:
        notices.append(f'{dropped:,} rows with missing targets were excluded before splitting; targets were never imputed.')
    stratified = False
    if config.problem == 'classification':
        counts = y.value_counts()
        stratified = counts.min() >= 2 and ntest >= len(counts) and ntrain >= len(counts)
        if not stratified:
            notices.append('Stratification was not feasible: each class needs at least two rows and both split sizes '
                           'must accommodate every class. A reproducible unstratified split was used.')
    local_train, local_test = train_test_split(np.arange(len(y)), test_size=config.test_size,
                                              random_state=config.random_seed, stratify=y if stratified else None)
    train_positions, test_positions = positions[local_train], positions[local_test]
    y_train, y_test = y.iloc[local_train], y.iloc[local_test]
    if config.problem == 'classification':
        if y_train.nunique() < 2 or not set(y.unique()).issubset(set(y_train.unique())):
            raise ConfigurationError('The training split does not contain every target class. Add class examples or adjust '
                                     'test size/seed; this configuration cannot support reliable classification.')
        if not set(y_train.unique()).issubset(set(y_test.unique())):
            notices.append('Some target classes are absent from the test split; later per-class evaluation will be limited.')
    X_train = frame.iloc[train_positions].loc[:, list(config.features)]
    X_test = frame.iloc[test_positions].loc[:, list(config.features)]
    # Check train-only suitability and encoded width before allocating transformed matrices.
    width = len(config.numerical)
    for name in config.numerical:
        finite = numeric_input(X_train[[name]])
        if np.isnan(finite).all() and config.numerical_imputation != 'constant':
            raise ConfigurationError(f'{name!r} has no finite training values. Choose constant imputation or exclude it.')
    for name in config.categorical:
        values = X_train[name].dropna().astype(str)
        if values.empty and config.categorical_imputation != 'constant':
            raise ConfigurationError(f'{name!r} has no observed training categories. Choose constant imputation or exclude it.')
        width += values.nunique() + int(config.categorical_imputation == 'constant' and X_train[name].isna().any()
                                      and config.categorical_constant not in set(values))
        if config.categorical_imputation == 'constant' and config.categorical_constant in set(values):
            notices.append(f'{name!r}: the fill label is already a real category; imputed values will share that category.')
    if width > MAX_ENCODED_FEATURES:
        raise ConfigurationError(f'One-hot encoding would exceed {MAX_ENCODED_FEATURES:,} features. Exclude high-cardinality identifiers/text.')
    infinite = sum(int(frame[name].isin([np.inf,-np.inf]).sum()) for name in config.numerical)
    if infinite:
        notices.append(f'{infinite:,} infinite numerical feature values are treated as missing inside the pipeline.')
    transformer = build_preprocessor(config)
    try:
        transformed_train = transformer.fit_transform(X_train)
        transformed_test = transformer.transform(X_test)
    except (ValueError, TypeError) as exc:
        raise ConfigurationError(f'Preprocessing could not prepare these feature values: {exc}') from exc
    for matrix in (transformed_train, transformed_test):
        data = matrix.data if hasattr(matrix, 'toarray') else matrix
        if not np.isfinite(data).all():
            raise ConfigurationError('Preprocessing produced nonfinite values. Check extreme magnitudes or change scaling.')
    names = transformer.get_feature_names_out()
    return PreparedData(config, transformer, X_train, X_test, y_train, y_test,
                        transformed_train, transformed_test, names, train_positions, test_positions,
                        dropped, bool(stratified), notices)


def training_preview(result: PreparedData, rows: int = 10, columns: int = 50) -> pd.DataFrame:
    """Densify only a bounded slice, never the complete encoded dataset."""
    rows, columns = max(1,min(int(rows),25)), max(1,min(int(columns),50))
    sample = result.X_train[:rows,:columns]
    if hasattr(sample, 'toarray'):
        sample = sample.toarray()
    return pd.DataFrame(sample, columns=result.feature_names[:columns], index=result.train_positions[:len(sample)])
