"""Separate score and timing axes for Model Arena comparisons."""
import plotly.graph_objects as go

from src.eda.charts import LIME, finish, label


def comparison_chart(ranked, field):
    data = ranked.loc[ranked[field].notna()]
    colors = [LIME if rank == 1 else '#94AEDA' for rank in data['Rank'].fillna(0)]
    figure = go.Figure(go.Bar(x=data[field].tolist(), y=[label(name) for name in data.Model],
                              orientation='h',marker_color=colors,
                              hovertemplate='%{y}<br>%{x:.8g}<extra></extra>'))
    finish(figure,field,'Model')
    figure.update_xaxes(rangemode='tozero')
    figure.update_yaxes(autorange='reversed',type='category')
    return figure


def tradeoff_chart(data, metric, timing):
    figure = go.Figure(go.Scatter(x=data[timing].tolist(), y=data[metric.label].tolist(),mode='markers',
                                  marker=dict(color=LIME,size=12),text=[label(name) for name in data.Model],
                                  hovertemplate='%{text}<br>Time: %{x:.8g} s<br>Score: %{y:.8g}<extra></extra>'))
    return finish(figure,timing,metric.label)
