"""Bounded regression diagnostic data and Plotly figures, independent of Streamlit."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.eda.charts import LIME, finish, histogram_chart

MAX_SCATTER_ROWS = 5_000


def diagnostic_data(result, positions, seed=42):
    """Sample paired rows only for scatter plots; histogram counts all finite residuals."""
    finite = np.isfinite(result.actual) & np.isfinite(result.predictions) & np.isfinite(result.residuals)
    eligible = np.flatnonzero(finite)
    selected = eligible
    if len(selected) > MAX_SCATTER_ROWS:
        selected = np.sort(np.random.default_rng(seed).choice(selected, MAX_SCATTER_ROWS, replace=False))
    points = pd.DataFrame({'Actual': result.actual[selected], 'Predicted': result.predictions[selected],
                           'Residual': result.residuals[selected], 'Row': np.asarray(positions)[selected]})
    residuals = result.residuals[np.isfinite(result.residuals)]
    histogram = pd.DataFrame(columns=['Left','Right','Count'])
    reason = None
    if len(residuals):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                counts, edges = np.histogram(residuals, bins=min(40, max(1, len(residuals))))
            if not np.isfinite(edges).all():
                raise ValueError('Histogram edges are not finite.')
            histogram = pd.DataFrame({'Left':edges[:-1], 'Right':edges[1:], 'Count':counts})
        except (ValueError, FloatingPointError, OverflowError) as exc:
            reason = f'Residual histogram unavailable for this numeric range: {exc}'
    else:
        reason = 'No finite residuals are available for a histogram.'
    return {'points': points, 'eligible':len(eligible), 'omitted':int((~finite).sum()),
            'histogram':histogram, 'histogram_reason':reason}


def actual_prediction_chart(data):
    points = data['points']
    figure = go.Figure(go.Scattergl(x=points.Actual.tolist(), y=points.Predicted.tolist(), mode='markers',
                                   marker=dict(color=LIME, opacity=.6, size=6), customdata=points.Row.tolist(),
                                   hovertemplate='Row: %{customdata}<br>Actual: %{x:.6g}<br>Predicted: %{y:.6g}<extra></extra>'))
    if not points.empty:
        low = float(min(points.Actual.min(), points.Predicted.min()))
        high = float(max(points.Actual.max(), points.Predicted.max()))
        if low == high:
            padding = max(1., abs(low)*.05)
            lower, upper = low-padding, high+padding
            low = lower if np.isfinite(lower) else low
            high = upper if np.isfinite(upper) else high
        figure.add_trace(go.Scatter(x=[low,high], y=[low,high], mode='lines',
                                   line=dict(color='#EDF0EC', dash='dash'), name='Perfect predictions', hoverinfo='skip'))
    return finish(figure, 'Actual target', 'Predicted target')


def residual_prediction_chart(data):
    points = data['points']
    figure = go.Figure(go.Scattergl(x=points.Predicted.tolist(), y=points.Residual.tolist(), mode='markers',
                                   marker=dict(color=LIME, opacity=.6, size=6), customdata=points.Row.tolist(),
                                   hovertemplate='Row: %{customdata}<br>Predicted: %{x:.6g}<br>Residual: %{y:.6g}<extra></extra>'))
    figure.add_hline(y=0, line_dash='dash', line_color='#EDF0EC')
    return finish(figure, 'Predicted target', 'Residual (actual − predicted)')


def residual_distribution_chart(data):
    return histogram_chart(data, 'Residual (actual − predicted)')
