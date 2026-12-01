"""Classification controls and views; computation lives in src.ml.classification."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ml.classification import MODEL_NAMES, comparison_table, run_classification
from src.ml.preprocessing import ConfigurationError
from src.ml.insights import commit_experiment_run


def classification_workspace(prepared):
    st.header('Train classification models', anchor=False)
    if prepared.config.problem != 'classification':
        st.info('Regression preprocessing is available. Regression model training is not implemented yet.')
        return
    selected = st.multiselect('Classification models', MODEL_NAMES, default=list(MODEL_NAMES[:2]),
                              key='classification_models', persist_state='session')
    st.caption('All models use the prepared split and training-only preprocessing. '
               'Defaults: logistic regression (1,000 iterations), decision tree, random forest (100 trees), '
               'KNN (up to 5 neighbors), and RBF SVC with probabilities. '
               'SVC is limited to 10,000 training rows; other models still run if it cannot.')
    if st.button('Train selected models', type='primary', key='classification_train', disabled=not selected):
        progress = st.progress(0., text='Starting classification…')
        try:
            completed = run_classification(
                prepared, selected,
                lambda done, total, result: progress.progress(done/total, text=f'{result.name}: {result.status} ({done}/{total})'))
            commit_experiment_run(prepared, completed)
        except ConfigurationError as exc:
            st.error(str(exc))
        finally:
            progress.empty()
    run = getattr(prepared, 'classification_run', None)
    if run is None:
        st.info('No classification results yet. Select models and start training to evaluate this holdout split.')
        return
    st.header('Classification results', anchor=False)
    st.caption('Latest completed run for this prepared configuration. Changing model selection does not retrain. '
               'Training again replaces this run; preparing a different configuration clears its results.')
    st.dataframe(comparison_table(run), hide_index=True, width='stretch')
    st.caption('Precision, recall and F1 are macro averages: every trained class has equal weight, including classes '
               'absent from the test split. Undefined values are set to zero. Training time excludes preprocessing; '
               'prediction time includes labels and probabilities, excluding metric calculation. Times are wall-clock seconds.')
    failed = [result for result in run.results if result.status == 'failed']
    for result in failed:
        st.error(f'{result.name} failed: {result.error}')
    successful = [result for result in run.results if result.status == 'succeeded']
    if not successful:
        st.info('No models completed successfully. Review the errors and configuration before retrying.')
        return
    name = st.selectbox('Explore model', [result.name for result in successful], key='classification_detail')
    result = next(result for result in successful if result.name == name)
    for notice in result.notices:
        st.warning(notice)
    if result.roc_auc_reason:
        st.info(result.roc_auc_reason)
    elif result.positive_label is not None:
        st.text(f'Binary ROC-AUC positive label: {result.positive_label} (second label in classifier order).')
    else:
        st.caption('Multiclass ROC-AUC uses macro-averaged one-vs-rest class probabilities.')
    st.subheader('Confusion matrix', anchor=False)
    labels = result.labels
    if len(labels) > 30:
        shown = st.multiselect('Classes to display (up to 30)', labels, default=labels[:15], max_selections=30,
                               key=f'classification_matrix_{name}')
        st.caption('Displaying a submatrix only: predictions involving omitted classes are not shown. Metrics use every class.')
    else:
        shown = labels
    if shown:
        positions = [labels.index(label) for label in shown]
        matrix = result.confusion[np.ix_(positions, positions)]
        figure = go.Figure(go.Heatmap(z=matrix, x=shown, y=shown, colorscale=[[0,'#222628'],[1,'#C4F36B']],
                                     hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Rows: %{z}<extra></extra>'))
        figure.update_layout(template='plotly_dark', paper_bgcolor='#131517', plot_bgcolor='#222628',
                             font_color='#EDF0EC', xaxis_title='Predicted label', yaxis_title='Actual label', height=500)
        figure.update_xaxes(type='category')
        figure.update_yaxes(type='category', autorange='reversed')
        st.plotly_chart(figure, width='stretch')
    st.subheader('Classification report', anchor=False)
    records = [{'Class / average': label, **values} for label, values in result.report.items() if isinstance(values, dict)]
    st.dataframe(pd.DataFrame(records), hide_index=True, width='stretch', height=350)
    st.caption('Support is the number of actual test rows. Weighted averages weight each class by its support.')
    with st.expander('Test predictions'):
        st.dataframe(pd.DataFrame({'Original row position': run.test_positions[:100],
                                   'Actual': result.actual[:100], 'Predicted': result.predictions[:100]}),
                     hide_index=True, width='stretch')
        st.caption('First 100 held-out rows at most, in split order. All test predictions are retained in session memory.')
    st.caption('A single random holdout is an estimate of generalization. Repeatedly choosing models against the same '
               'test set can bias that estimate. Cross-validation and independent final validation are not implemented.')
