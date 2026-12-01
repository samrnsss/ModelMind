"""Initial experiment setup and training-only preprocessing preview."""
from dataclasses import asdict

import pandas as pd
import streamlit as st

from src.ml.preprocessing import ConfigurationError, PreprocessingConfig, prepare_data, training_preview
from src.ui.classification import classification_workspace
from src.ui.regression import regression_workspace


def experiment_setup(active):
    st.text(active.name)
    st.caption('Configure a holdout split, prepare your features and evaluate classification or regression models.')
    previous = getattr(active, 'prepared_experiment', None)
    names = list(active.frame.columns)
    if len(names) < 2:
        st.info('A target and at least one feature column are required.')
        return
    st.header('Define your prediction task', anchor=False)
    target = st.selectbox('Target column', names, index=None, placeholder='Choose the outcome to predict',
                          key=f'prep_target_{active.fingerprint}', persist_state='session')
    if target is None:
        st.caption('Select a target to configure input features.')
        return
    kinds = dict(zip(active.columns['Column'], active.columns['Feature type']))
    candidates = [name for name in names if name != target]
    selection_key = f'{active.fingerprint}_{target}'
    features = st.multiselect('Input features', candidates,
                              default=[name for name in candidates if kinds.get(name) != 'datetime'],
                              key=f'prep_features_{selection_key}', persist_state='session',
                              help='Remove unwanted columns here. The target is always excluded.')
    st.caption(f'{len(candidates)-len(features):,} non-target columns excluded. Review identifiers, dates and free text before proceeding.')
    numerical = st.multiselect('Treat as numerical', features,
                               default=[name for name in features if kinds.get(name)=='numerical'],
                               key=f'prep_numeric_{selection_key}', persist_state='session',
                               help='Initial assignments reuse the column profile. All other selected features are categorical.')
    categorical = [name for name in features if name not in numerical]
    st.caption('Categorical features (one-hot encoded):')
    st.text(', '.join(categorical) if categorical else 'None')
    st.caption('Categorical labels are converted to strings. Numeric infinities are treated as missing. '
               'Datetime engineering is not supported; ISO-date text should generally be excluded.')
    problem = st.selectbox('Problem type', ['classification','regression'], key=f'prep_problem_{selection_key}', persist_state='session')
    left, right = st.columns(2)
    with left:
        test_size = st.slider('Test fraction', .05, .5, .2, .05, key='prep_test_size', persist_state='session')
    with right:
        seed = st.number_input('Random seed', min_value=0, max_value=2**32-1, value=42, step=1, key='prep_seed', persist_state='session')
    missing = st.selectbox('Missing target values', ['error','drop'],
                           format_func=lambda option: 'Reject configuration' if option=='error' else 'Drop rows with missing targets',
                           key='prep_missing_target', persist_state='session')
    st.caption('Classification is stratified when possible. An unsuitable training split is rejected; fallback splits are disclosed. '
               'Random splitting assumes independent observations—time-series and grouped splits are not implemented.')

    st.header('Choose preprocessing', anchor=False)
    left, right = st.columns(2, gap='large')
    with left:
        with st.container(border=True):
            st.subheader('Numerical features', anchor=False)
            num_impute = st.selectbox('Numerical imputation', ['median','mean','constant'], key='prep_num_impute', persist_state='session')
            num_fill = st.number_input('Numerical constant', value=0., key='prep_num_fill', persist_state='session',
                                       help='Used only with constant imputation.')
            scaling = st.selectbox('Scaling', ['standard','minmax','none'], key='prep_scaling', persist_state='session',
                                   format_func=lambda item: {'standard':'StandardScaler','minmax':'MinMaxScaler','none':'No scaling'}[item])
    with right:
        with st.container(border=True):
            st.subheader('Categorical features', anchor=False)
            cat_impute = st.selectbox('Categorical imputation', ['most_frequent','constant'], key='prep_cat_impute', persist_state='session')
            cat_fill = st.text_input('Categorical constant', value='__missing__', key='prep_cat_fill', persist_state='session',
                                     help='Used only with constant imputation; choose a label not already in your data.')
            st.caption('OneHotEncoder ignores unseen categories: their encoded block becomes all zeros. '
                       'Training-only category vocabulary; sparse output where possible.')
    config = PreprocessingConfig(target, tuple(features), tuple(numerical), problem, test_size, int(seed),
                                 num_impute, num_fill, scaling, cat_impute, cat_fill, missing)
    if st.button('Prepare training data', icon=':material/tune:'):
        try:
            if previous is None or previous.config != config:
                with st.spinner('Splitting data and fitting training-only preprocessing…'):
                    prepared = prepare_data(active.frame, config)
                active.prepared_experiment = prepared
                previous = prepared
        except (ConfigurationError, MemoryError) as exc:
            st.error(str(exc) if not isinstance(exc,MemoryError) else 'Insufficient memory. Reduce the number of selected features.')
    if previous is None:
        st.caption('No preprocessing has been fitted. Prepare training data to inspect the result.')
        return
    if previous.config != config:
        st.info('Configuration differs from the prepared result. Click Prepare training data to create a new preview.')
        return
    st.header('Training data preview', anchor=False)
    st.markdown(f'**Training:** {previous.X_train.shape[0]:,} rows × {previous.X_train.shape[1]:,} features · '
                f'**Test:** {previous.X_test.shape[0]:,} rows × {previous.X_test.shape[1]:,} features')
    st.caption(f'Target: {target} · Stratified: {"yes" if previous.stratified else "no"} · '
               f'Missing-target rows excluded: {previous.dropped_targets:,}. '
               'Imputers, scalers and encoders were fitted on training rows only.')
    for notice in previous.notices:
        st.warning(notice)
    rows = st.selectbox('Preview training rows', [5,10,25], index=1, key='prep_preview_rows')
    st.dataframe(training_preview(previous, rows), width='stretch')
    st.caption('First 50 transformed columns at most. Index shows original zero-based row positions. '
               'Only this small slice is converted from sparse to dense; test values are not shown.')
    with st.expander('All transformed feature names'):
        st.dataframe(pd.DataFrame({'Feature':previous.feature_names}), hide_index=True, width='stretch', height=350)
        st.caption('Encoded names use length-prefixed column/category labels to avoid naming collisions.')
    with st.expander('Prepared configuration'):
        st.json(asdict(previous.config))
    st.caption('This is a preprocessing preview, not a trained predictive model. For future cross-validation, '
               'fit a fresh copy of the complete preprocessing/model pipeline within each training fold.')
    if previous.config.problem == 'regression':
        regression_workspace(previous)
    else:
        classification_workspace(previous)
