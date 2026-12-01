"""Data Analysis controls and interpretation; calculations live in src.eda."""
import pandas as pd
import streamlit as st

from src.eda import analysis as eda
from src.eda import charts


def show_chart(fig, key):
    st.plotly_chart(fig, theme=None, width='stretch', key=key,
                    config={'displaylogo': False, 'scrollZoom': False})


def exclusion_note(result):
    st.caption(f"{result['eligible']:,} eligible rows · {result['excluded']:,} rows excluded for missing or infinite values.")


def box_note():
    st.caption('Boxes use all eligible values. Whiskers end at observed values within 1.5×IQR; '
               'individual outlier points are omitted. Outlier counts remain available on hover.')


def distribution_panel(active, kinds):
    st.header('Understand a feature', anchor=False)
    name = st.selectbox('Feature to explore', list(kinds), key=f'eda_feature_{active.fingerprint}')
    kind = kinds[name]
    st.caption(f'Initial feature estimate: {kind}. {eda.recommendation(kind)}')
    if kind == 'numerical':
        bins = st.slider('Histogram bins', 5, 80, 30, 5, key='eda_bins')
        result = eda.cached(active, ('distribution', name, bins),
                            lambda: eda.numerical_distribution(active.frame[name], bins))
        exclusion_note(result)
        if not result['eligible']:
            st.info('This feature has no finite numerical values to display.')
            return
        show_chart(charts.histogram_chart(result, name), 'eda_histogram')
        st.subheader('Location and spread', anchor=False)
        stats = result['stats']
        if stats.get('Statistic notes'):
            st.caption(stats['Statistic notes'])
        st.dataframe(pd.DataFrame([{key: stats[key] for key in
                     ['Mean','Median','Std deviation','Minimum','Maximum','Skewness']}]),
                     hide_index=True, width='stretch')
        st.caption('Statistics use all finite values. Standard deviation uses n−1; skewness needs '
                   'at least three values and nonzero variation. Undefined values are blank.')
        show_chart(charts.box_chart(pd.DataFrame([{'Category': name, **stats}]), name), 'eda_box')
        box_note()
    elif kind in ('categorical', 'boolean'):
        top = st.slider('Top categories', 5, eda.MAX_CATEGORIES, 10, key='eda_top')
        result = eda.cached(active, ('categories', name, top),
                            lambda: eda.categorical_distribution(active.frame[name], top))
        exclusion_note(result)
        if not result['eligible']:
            st.info('This feature has no observed categories to display.')
            return
        st.caption(f"{result['unique']:,} distinct categories. Percentages use all eligible values, not just the top categories.")
        show_chart(charts.frequency_chart(result), 'eda_frequencies')
        if result['remainder']:
            st.caption('The combined remainder is an aggregate, not an original category.')
        with st.expander('Frequency and percentage details'):
            st.dataframe(result['table'], hide_index=True, width='stretch')
    else:
        st.info('Datetime and unknown/all-null features are not supported for distributions in this checkpoint. '
                'Choose a numerical, categorical or boolean feature.')


def render_relationship(result, key):
    exclusion_note(result)
    if not result['eligible']:
        st.info('No rows have valid values for both selected features.')
        return
    if result['kind'] == 'scatter':
        st.caption(f"Showing {len(result['data']):,} of {result['eligible']:,} eligible pairs. "
                   + ('Uniform sample without replacement, fixed seed 42; rare patterns may be absent.'
                      if result['sampled'] else 'Every eligible pair is shown.'))
        show_chart(charts.scatter_chart(result), key)
    elif result['kind'] == 'box':
        st.caption('Top 10 categories by eligible pair count, plus a combined remainder when needed. '
                   'Group counts may differ; combining categories can conceal subgroup patterns.')
        show_chart(charts.box_chart(result['data'], result['numeric'], result['category']), key)
        box_note()
    else:
        st.caption('Full-data co-occurrence counts. Each axis shows its top 10 categories plus a combined remainder. '
                   'Counts reflect group size and do not establish statistical association.')
        show_chart(charts.heatmap_chart(result['data'], result['x'], result['y']), key)


def relationship_panel(active, kinds):
    st.header('Explore relationships', anchor=False)
    names = list(kinds)
    if len(names) < 2:
        st.info('At least two features are needed to explore a relationship.')
        return
    left, right = st.columns(2)
    with left:
        first = st.selectbox('First feature', names, key=f'eda_first_{active.fingerprint}')
    with right:
        second = st.selectbox('Second feature', names, index=1, key=f'eda_second_{active.fingerprint}')
    st.caption(eda.recommendation(kinds[first], kinds[second]))
    if first == second:
        st.info('Select two different features.')
        return
    if any(kinds[n] not in ('numerical','categorical','boolean') for n in (first,second)):
        st.info('Choose numerical, categorical or boolean features. Dates and unknown types are not supported here.')
        return
    result = eda.cached(active, ('relationship', first, second, kinds[first], kinds[second]),
                        lambda: eda.relationship(active.frame, first, second, kinds[first], kinds[second]))
    render_relationship(result, 'eda_relationship')


def correlation_panel(active, kinds):
    st.header('Look for linear relationships', anchor=False)
    st.markdown('**Correlation does not imply causation.** Pearson r describes linear association; '
                'it can miss nonlinear patterns and is sensitive to outliers.')
    names = [name for name, kind in kinds.items() if kind == 'numerical']
    st.caption('Uses initial numerical feature estimates. Identifier-like and encoded categorical columns '
               'are excluded from this selection. No feature labels are changed.')
    if len(names) < 2:
        st.info('At least two numerical features are required for correlation analysis.')
        return
    selected = st.multiselect('Numerical features', names, default=names[:6],
                              max_selections=eda.MAX_CORRELATION_COLUMNS,
                              key=f'eda_correlation_columns_{active.fingerprint}')
    if len(selected) < 2:
        st.info('Select at least two numerical features (up to 20).')
        return
    result = eda.cached(active, ('correlations', tuple(selected)), lambda: eda.correlations(active.frame, selected))
    st.caption('All pairwise finite observations are used—never sampled. At least three paired values are required. '
               'Blank cells mean insufficient observations or zero variation. Hover to see each pair’s sample size; '
               'pairs can use different rows.')
    show_chart(charts.heatmap_chart(result['matrix'], '', '', result['observations']), 'eda_correlation_heatmap')
    threshold = st.slider('Strong correlation threshold (absolute r)', .5, 1., eda.STRONG_CORRELATION, .05)
    pairs = result['pairs']
    strong = pairs.loc[pairs['Pearson r'].abs() >= threshold]
    st.subheader('Strongly correlated pairs', anchor=False)
    st.caption('This threshold is a review aid, not a significance test. Small paired samples can produce unstable correlations.')
    if strong.empty:
        st.caption('No pairs meet the selected threshold.')
    else:
        st.dataframe(strong, hide_index=True, width='stretch',
                     column_config={'Pearson r': st.column_config.NumberColumn(format='%.3f')})
    if not pairs.empty:
        index = st.selectbox('Explore a correlation pair', list(range(len(pairs))),
                             format_func=lambda i: f"{pairs.iloc[i]['First feature']} / {pairs.iloc[i]['Second feature']} "
                                                   f"(r={pairs.iloc[i]['Pearson r']:.3f})")
        row = pairs.iloc[index]
        first, second = row['First feature'], row['Second feature']
        scatter = eda.cached(active, ('relationship', first, second, 'numerical', 'numerical'),
                             lambda: eda.relationship(active.frame, first, second, 'numerical','numerical'))
        render_relationship(scatter, 'eda_correlation_scatter')


def eda_workspace(active):
    if active.frame.empty or active.columns.empty:
        st.info('The active dataset has no observations to explore.')
        return
    st.text(active.name)
    st.caption('Explore actual observations from your active dataset. Recommendations follow its initial feature classifications.')
    kinds = dict(zip(active.columns['Column'], active.columns['Feature type']))
    mode = st.segmented_control('Explorer', ['Distributions','Relationships','Correlations'],
                                default='Distributions', required=True, key='eda_mode')
    try:
        if mode == 'Distributions':
            distribution_panel(active, kinds)
        elif mode == 'Relationships':
            relationship_panel(active, kinds)
        elif mode == 'Correlations':
            correlation_panel(active, kinds)
    except ValueError as exc:
        st.warning(str(exc))
