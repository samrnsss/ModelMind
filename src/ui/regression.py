"""Regression experiment controls and diagnostic views."""
import pandas as pd
import streamlit as st

from src.ml.classification import comparison_table
from src.ml.preprocessing import ConfigurationError
from src.ml.insights import commit_experiment_run
from src.ml.regression import MODEL_NAMES, run_regression
from src.ml.regression_charts import (diagnostic_data, actual_prediction_chart,
                                      residual_prediction_chart, residual_distribution_chart)


def regression_workspace(prepared):
    st.header('Train regression models', anchor=False)
    selected = st.multiselect('Regression models', MODEL_NAMES, default=list(MODEL_NAMES[:2]),
                              key='regression_models', persist_state='session')
    st.caption('Shared prepared split and training-only preprocessing. Defaults: linear regression, ridge (alpha = 1), '
               'decision tree (no depth limit), random forest (100 trees), and KNN (up to 5 neighbors). '
               'The configured random seed is used by tree models. No hyperparameter tuning is performed.')
    if st.button('Train selected models', type='primary', key='regression_train', disabled=not selected):
        progress = st.progress(0., text='Starting regression…')
        try:
            completed = run_regression(
                prepared, selected,
                lambda done,total,result: progress.progress(done/total, text=f'{result.name}: {result.status} ({done}/{total})'))
            commit_experiment_run(prepared, completed)
        except ConfigurationError as exc:
            st.error(str(exc))
        finally:
            progress.empty()
    run = getattr(prepared, 'regression_run', None)
    if run is None:
        st.info('No regression results yet. Select models and start training to evaluate this holdout split.')
        return
    st.header('Regression results', anchor=False)
    st.caption('Latest completed run for this configuration. Navigation and model-selection changes do not retrain. '
               'Explicit retraining replaces this run; preparing a new configuration clears its results.')
    # Both engines expose the same common result fields, so the existing table is reusable.
    st.dataframe(comparison_table(run), hide_index=True, width='stretch')
    st.caption('Lower MAE, MSE and RMSE are better. MAE and RMSE use target units; MSE uses squared units. '
               'R² is best at 1 and can be negative. Blank metrics are unavailable; reasons appear below. '
               'Metrics use every test row. Timings measure model fitting and prediction only, excluding preprocessing and evaluation.')
    for result in run.results:
        if result.status == 'failed':
            st.error(f'{result.name} failed: {result.error}')
    successful = [result for result in run.results if result.status == 'succeeded']
    if not successful:
        st.info('No models completed successfully. Review the errors and configuration before retrying.')
        return
    name = st.selectbox('Explore regression model', [result.name for result in successful], key='regression_detail')
    result = next(result for result in successful if result.name == name)
    for notice in result.notices:
        st.warning(notice)
    for metric, reason in result.metric_reasons.items():
        st.info(f'{metric}: {reason}')
    data = diagnostic_data(result, run.test_positions, run.config.random_seed)
    st.caption(f'Scatter plots show {len(data["points"]):,} of {data["eligible"]:,} eligible held-out rows '
               f'(reproducible sample above 5,000). {data["omitted"]:,} rows with nonfinite values omitted from scatter plots. '
               'The residual histogram counts all finite residuals; metrics are never sampled.')
    st.subheader('Actual vs predicted', anchor=False)
    st.caption('Points near the dashed diagonal are accurate predictions. Points above it are overpredictions; '
               'points below it are underpredictions.')
    if data['points'].empty:
        st.info('No finite paired observations are available for scatter plots.')
    else:
        st.plotly_chart(actual_prediction_chart(data), width='stretch', key='regression_actual_plot')
    st.subheader('Residual analysis', anchor=False)
    st.caption('Residual = actual − predicted. Positive residuals mean underprediction. '
               'A distribution centered near zero suggests little average bias; curves or widening spread '
               'against predicted values can indicate systematic errors or changing error variance.')
    if data['histogram_reason']:
        st.info(data['histogram_reason'])
    else:
        st.plotly_chart(residual_distribution_chart(data), width='stretch', key='regression_distribution_plot')
    if not data['points'].empty:
        st.plotly_chart(residual_prediction_chart(data), width='stretch', key='regression_residual_plot')
    with st.expander('Test predictions and residuals'):
        st.dataframe(pd.DataFrame({'Original row position':run.test_positions[:100], 'Actual':result.actual[:100],
                                   'Predicted':result.predictions[:100], 'Residual':result.residuals[:100]}),
                     hide_index=True, width='stretch')
        st.caption('First 100 held-out rows in split order. All test predictions and residuals remain in session memory.')
    st.caption('These diagnostics describe one random holdout. Repeated model selection on that same test set can bias '
               'performance estimates. Cross-validation and independent final validation are not implemented.')
