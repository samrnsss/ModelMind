"""Plotly figures from bounded EDA summaries; no Streamlit dependencies."""
from html import escape
import plotly.graph_objects as go

LIME = '#C4F36B'


def label(value):
    return escape(str(value))


def finish(fig, x_title='', y_title=''):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#131517', plot_bgcolor='#1D2023',
                      font=dict(color='#EDF0EC', size=13), height=480,
                      margin=dict(l=50, r=25, t=30, b=70), showlegend=False,
                      xaxis_title=label(x_title), yaxis_title=label(y_title))
    fig.update_xaxes(gridcolor='#333738', automargin=True)
    fig.update_yaxes(gridcolor='#333738', automargin=True)
    return fig


def histogram_chart(result, name):
    table = result['histogram']
    fig = go.Figure(go.Bar(x=(table.Left/2 + table.Right/2).tolist(), y=table.Count.tolist(),
                          width=(table.Right-table.Left).tolist(), marker_color=LIME,
                          customdata=table[['Left','Right']].to_numpy(),
                          hovertemplate='Range: %{customdata[0]:.5g} to %{customdata[1]:.5g}<br>Count: %{y}<extra></extra>'))
    fig.update_layout(bargap=.03)
    return finish(fig, name, 'Frequency')


def box_chart(table, numeric, category=''):
    fig = go.Figure(go.Box(x=[label(x) for x in table['Category']],
                          q1=table['25%'].tolist(), median=table['Median'].tolist(), q3=table['75%'].tolist(),
                          lowerfence=table['Lower whisker'].tolist(), upperfence=table['Upper whisker'].tolist(),
                          boxpoints=False, marker_color=LIME, line_color=LIME,
                          customdata=table[['Finite values','Outliers']].to_numpy(),
                          hovertemplate='%{x}<br>Median: %{median:.5g}<br>Q1: %{q1:.5g}<br>Q3: %{q3:.5g}'
                                        '<br>Finite rows: %{customdata[0]}<br>Outside whiskers: %{customdata[1]}<extra></extra>'))
    finish(fig, category, numeric)
    labels = [label(x) for x in table['Category']]
    fig.update_xaxes(tickmode='array', tickvals=labels,
                     ticktext=[x[:30]+'…' if len(x)>30 else x for x in labels])
    return fig


def frequency_chart(result):
    table = result['table']
    labels = [label(x) for x in table.Category]
    fig = go.Figure(go.Bar(x=table.Frequency.tolist(), y=labels, orientation='h', marker_color=LIME,
                          customdata=table[['Percentage']].to_numpy(),
                          hovertemplate='%{y}<br>Count: %{x}<br>%{customdata[0]:.2f}% of eligible values<extra></extra>'))
    finish(fig, 'Frequency', 'Category')
    fig.update_yaxes(autorange='reversed', tickmode='array', tickvals=labels,
                     ticktext=[x[:45]+'…' if len(x)>45 else x for x in labels])
    fig.update_layout(height=max(420, min(750, len(labels)*28+100)))
    return fig


def scatter_chart(result):
    points = result['data']
    return finish(go.Figure(go.Scattergl(x=points.x.tolist(), y=points.y.tolist(), mode='markers',
                                        marker=dict(color=LIME, size=6, opacity=.55),
                                        hovertemplate='%{x:.6g}, %{y:.6g}<extra></extra>')),
                  result['x'], result['y'])


def heatmap_chart(matrix, x_title, y_title, observations=None):
    correlation = observations is not None
    trace = dict(z=matrix.to_numpy(), x=[label(x) for x in matrix.columns], y=[label(x) for x in matrix.index],
                 colorscale=[[0,'#26302A'],[1,LIME]], colorbar=dict(title='Count'),
                 hovertemplate='%{x} × %{y}<br>Count: %{z}<extra></extra>', hoverongaps=False)
    if correlation:
        trace.update(zmin=-1, zmax=1, zmid=0, colorscale=[[0,'#94AEDA'],[.5,'#252A2C'],[1,LIME]],
                     colorbar=dict(title='Pearson r'), customdata=observations.to_numpy(),
                     hovertemplate='%{x} × %{y}<br>r: %{z:.3f}<br>Paired rows: %{customdata}<extra></extra>')
    fig = finish(go.Figure(go.Heatmap(**trace)), x_title, y_title)
    for update, labels in ((fig.update_xaxes, trace['x']), (fig.update_yaxes, trace['y'])):
        update(tickmode='array', tickvals=labels,
               ticktext=[x[:30]+'…' if len(x)>30 else x for x in labels])
    return fig
