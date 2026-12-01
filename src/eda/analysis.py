"""Full-data aggregations with deterministic sampling only for scatter rendering."""
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.datasets.quality import numeric_statistics

MAX_SCATTER_POINTS = 5_000
MAX_CORRELATION_COLUMNS = 20
MAX_CATEGORIES = 20
RELATIONSHIP_CATEGORIES = 10
MIN_CORRELATION_ROWS = 3
STRONG_CORRELATION = 0.8
MAX_CACHE_ENTRIES = 8


def cached(active, key: tuple, calculate: Callable):
    """Cache compact results on this session's dataset; replacement/clear discards it."""
    if not hasattr(active, 'eda_cache'):
        active.eda_cache = {}
    cache = active.eda_cache
    if key not in cache:
        result = calculate()
        if len(cache) >= MAX_CACHE_ENTRIES:
            del cache[next(iter(cache))]
        cache[key] = result
    return cache[key]


def finite_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors='coerce').astype('float64')
    return values.where(np.isfinite(values))


def valid_categories(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series.dtype):
        series = series.mask(series.isin([float('inf'), float('-inf')]))
    return series.astype('string')


def box_summary(values: pd.Series) -> dict:
    values = finite_numeric(values).dropna()
    stats = numeric_statistics(values)
    if values.empty:
        return {**stats, 'Lower whisker': None, 'Upper whisker': None, 'Outliers': 0}
    q1, q3 = stats['25%'], stats['75%']
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = values[(values >= low) & (values <= high)]
    return {**stats, 'Lower whisker': float(inside.min()), 'Upper whisker': float(inside.max()),
            'Outliers': int(((values < low) | (values > high)).sum())}


def numerical_distribution(series: pd.Series, bins: int = 30) -> dict:
    values = finite_numeric(series).dropna()
    bins = max(5, min(int(bins), 80))
    if values.empty:
        return {'eligible': 0, 'excluded': len(series), 'histogram': pd.DataFrame(), 'stats': box_summary(values)}
    try:
        counts, edges = np.histogram(values.to_numpy(), bins=bins)
    except (ValueError, OverflowError, IndexError) as exc:
        raise ValueError('The numeric range is too extreme for stable histogram bins.') from exc
    if not np.isfinite(edges).all():
        raise ValueError('The numeric range is too extreme for stable histogram bins.')
    histogram = pd.DataFrame({'Left': edges[:-1], 'Right': edges[1:], 'Count': counts})
    return {'eligible': len(values), 'excluded': len(series)-len(values),
            'histogram': histogram, 'stats': box_summary(values)}


def category_groups(values: pd.Series, top: int) -> tuple[pd.Series, list[str], str | None]:
    counts = values.value_counts()
    top = max(1, min(int(top), MAX_CATEGORIES))
    labels = counts.head(top).index.tolist()
    remainder = None
    if len(counts) > top:
        remainder = 'Other categories (combined)'
        while remainder in counts.index:
            remainder += ' [aggregate]'
        mapped = values.where(values.isin(labels), remainder)
        labels.append(remainder)
    else:
        mapped = values
    return mapped, labels, remainder


def categorical_distribution(series: pd.Series, top: int = 10) -> dict:
    values = valid_categories(series).dropna()
    mapped, labels, remainder = category_groups(values, top)
    counts = mapped.value_counts().reindex(labels, fill_value=0)
    table = pd.DataFrame({'Category': labels, 'Frequency': counts.to_numpy(),
                          'Percentage': counts.to_numpy() / len(values) * 100 if len(values) else [],
                          'Aggregate': [label == remainder for label in labels]})
    return {'eligible': len(values), 'excluded': len(series)-len(values),
            'unique': values.nunique(), 'table': table, 'remainder': remainder}


def recommendation(first: str, second: str | None = None) -> str:
    categories = {'categorical', 'boolean'}
    if second is None:
        if first == 'numerical':
            return 'Histogram for shape and spread; box plot for median, quartiles and whiskers.'
        if first in categories:
            return 'Ranked category frequencies; combine rare categories to keep the chart readable.'
    elif first == second == 'numerical':
        return 'Scatter plot for the relationship between two numerical features.'
    elif (first in categories and second == 'numerical') or (second in categories and first == 'numerical'):
        return 'Grouped box plot to compare numerical distributions across categories.'
    elif first in categories and second in categories:
        return 'Count heatmap to inspect co-occurrence between two categorical features.'
    return 'No supported chart for this type combination. Datetime and unknown types are not plotted in this checkpoint.'


def relationship(frame: pd.DataFrame, x: str, y: str, x_type: str, y_type: str) -> dict:
    if x == y:
        raise ValueError('Select two different features.')
    supported = {'numerical', 'categorical', 'boolean'}
    if x_type not in supported or y_type not in supported:
        raise ValueError(recommendation(x_type, y_type))
    numeric_x, numeric_y = x_type == 'numerical', y_type == 'numerical'
    pair = pd.DataFrame({'x': finite_numeric(frame[x]) if numeric_x else valid_categories(frame[x]),
                         'y': finite_numeric(frame[y]) if numeric_y else valid_categories(frame[y])}).dropna()
    result = {'eligible': len(pair), 'excluded': len(frame)-len(pair), 'x': x, 'y': y}
    if numeric_x and numeric_y:
        points = pair.sample(MAX_SCATTER_POINTS, random_state=42) if len(pair) > MAX_SCATTER_POINTS else pair
        return {**result, 'kind': 'scatter', 'data': points, 'sampled': len(points) < len(pair)}
    if numeric_x or numeric_y:
        category_axis, numeric_axis = ('y', 'x') if numeric_x else ('x', 'y')
        mapped, labels, remainder = category_groups(pair[category_axis], RELATIONSHIP_CATEGORIES)
        groups = []
        for label in labels:
            groups.append({'Category': label, **box_summary(pair.loc[mapped == label, numeric_axis])})
        return {**result, 'kind': 'box', 'data': pd.DataFrame(groups), 'remainder': remainder,
                'category': y if numeric_x else x, 'numeric': x if numeric_x else y}
    x_values, x_labels, x_other = category_groups(pair.x, RELATIONSHIP_CATEGORIES)
    y_values, y_labels, y_other = category_groups(pair.y, RELATIONSHIP_CATEGORIES)
    matrix = pd.crosstab(y_values, x_values).reindex(index=y_labels, columns=x_labels, fill_value=0)
    return {**result, 'kind': 'heatmap', 'data': matrix, 'remainders': (x_other, y_other)}


def correlations(frame: pd.DataFrame, selected: list[str]) -> dict:
    selected = list(dict.fromkeys(selected))
    if len(selected) > MAX_CORRELATION_COLUMNS:
        raise ValueError(f'Select no more than {MAX_CORRELATION_COLUMNS} features.')
    if any(name not in frame or not pd.api.types.is_numeric_dtype(frame[name].dtype)
           or pd.api.types.is_bool_dtype(frame[name].dtype) for name in selected):
        raise ValueError('Pearson correlation requires numerical storage columns.')
    data = pd.DataFrame({name: finite_numeric(frame[name]) for name in selected})
    matrix = data.corr(method='pearson', min_periods=MIN_CORRELATION_ROWS)
    valid = data.notna().astype('int64')
    observations = valid.T.dot(valid) if selected else pd.DataFrame(dtype='int64')
    pairs = []
    for i, first in enumerate(selected):
        for second in selected[i+1:]:
            coefficient = matrix.loc[first, second]
            if pd.notna(coefficient) and np.isfinite(coefficient):
                pairs.append({'First feature': first, 'Second feature': second,
                              'Pearson r': float(coefficient), 'Paired rows': int(observations.loc[first, second])})
    pairs = pd.DataFrame(pairs, columns=['First feature','Second feature','Pearson r','Paired rows'])
    if not pairs.empty:
        pairs = pairs.iloc[pairs['Pearson r'].abs().argsort()[::-1]].reset_index(drop=True)
    return {'matrix': matrix, 'observations': observations, 'pairs': pairs}
