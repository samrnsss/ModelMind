"""Explain fitted models and stored holdout errors, with explicit interpretation limits."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.eda.charts import LIME, finish, label
from src.ml.arena import current_run
from src.ml.insights import importance_method, feature_influence, error_analysis


def insights_workspace(active):
    run=current_run(active)
    successful=[] if run is None else [item for item in run.results if item.status=='succeeded']
    if not successful:
        st.header('No trained model to explain',anchor=False)
        st.write('Train a classification or regression model to inspect feature influence and held-out prediction errors.')
        st.page_link('src/views/experiments.py',label='Open Experiments')
        return
    prepared=active.prepared_experiment
    st.text(f'{active.name} · {run.config.problem.title()} · Target: {run.config.target}')
    st.caption('Analysis of the latest compatible stored run. Unprepared configuration edits do not change this run.')
    name=st.selectbox('Model to explain',[item.name for item in successful],key=f'insights_model_{run.config.problem}',persist_state='session')
    result=next(item for item in successful if item.name==name)
    st.header('Feature influence',anchor=False)
    method=importance_method(result)
    selected=()
    class_index=0
    compute=method in ('native','coefficients')
    if method=='native':
        st.caption('Method: native impurity-based importance on transformed training features. '
                   'It measures split-criterion reduction, not held-out predictive value. High-cardinality features can be favored, '
                   'and correlated features can divide importance. Values are not causal effects.')
    elif method=='coefficients':
        model=result.pipeline.steps[-1][1]
        coef=np.asarray(model.coef_)
        if run.config.problem=='classification':
            classes=model.classes_.tolist()
            if coef.ndim==2 and len(coef)>1:
                chosen=st.selectbox('Coefficient class',classes,key=f'insights_class_{name}')
                class_index=classes.index(chosen)
                st.caption('Multiclass coefficients describe this class’s linear score in the joint softmax model. '
                           'They are not direct changes in class probability.')
            else:
                st.text(f'Positive coefficient increases log-odds of {classes[1]} relative to {classes[0]}.')
        else:
            st.caption('Coefficients describe changes in predicted target per unit of a transformed feature, holding other inputs fixed.')
        st.caption(f'Method: signed coefficients. Scaling: {run.config.scaling}. Numerical units follow the configured scaler; '
                   'one-hot features are category indicators. Full one-hot coding and correlated inputs can make individual coefficients '
                   'non-unique or dependent on regularization. Magnitudes across differently scaled features are not directly comparable. '
                   'Signs are associations in this fitted model, not causal effects.')
    elif method=='permutation':
        st.caption('Method: held-out permutation importance through the fitted pipeline. '
                   'Shuffle one original input column at a time so all its one-hot indicators remain together. '
                   'Uses at most 500 reproducibly sampled test rows, 10 selected features and 3 repeats. '
                   'Score is accuracy for classification or negative MAE for regression; positive importance is score deterioration. '
                   'Negative importance means shuffling improved this sampled score. Correlated features may mask each other’s influence. '
                   'Repeat SD measures shuffle variability, not a confidence interval. No model is refitted.')
        selected=st.multiselect('Features to permute',list(run.config.features),default=list(run.config.features[:5]),
                                max_selections=10,key=f'insights_features_{active.fingerprint}_{name}')
        compute=st.button('Calculate permutation importance',disabled=not selected,key='insights_permute')
        # Only show a cached result when it matches the currently selected options.
        entry=getattr(prepared,'insights_cache',{}).get(result.name,{})
        if entry.get('result') is result and entry.get('importance_key')==(method,tuple(selected),0):
            compute=True
    else:
        st.info('This fitted model does not expose a supported explanation method.')
    if compute:
        with st.spinner('Reading model influence…' if method!='permutation' else 'Calculating held-out permutation importance…'):
            influence=feature_influence(prepared,result,selected,class_index)
        if influence['error']:
            st.info(influence['error'])
        else:
            if method=='permutation':
                st.caption(f'{influence["rows"]:,} of {influence["total_rows"]:,} test rows · '
                           f'{influence["repeats"]} repeats · baseline {influence["scoring"]}: {influence["baseline"]:.6g}. '
                           'This explanation score does not replace full-test evaluation metrics.')
            table=influence['table'].head(20)
            fig=go.Figure(go.Bar(x=table.Influence.tolist(),y=[label(x) for x in table.Feature],orientation='h',
                                 marker_color=LIME,error_x=dict(type='data',array=table['Repeat SD'].tolist()) if 'Repeat SD' in table else None))
            finish(fig,'Signed coefficient' if method=='coefficients' else 'Importance','Feature')
            fig.update_yaxes(autorange='reversed',type='category')
            fig.update_xaxes(rangemode='tozero')
            st.plotly_chart(fig,width='stretch',key='insights_importance_chart')
            st.caption('Up to 20 features shown. Native/coefficient names come directly from fitted preprocessing, including one-hot categories. '
                       'Do not compare magnitudes across different explanation methods or models.')
            st.dataframe(table,hide_index=True,width='stretch')
            for sentence in influence['observations']:
                st.text(sentence)
    st.header('Held-out prediction errors',anchor=False)
    try:
        analysis=error_analysis(prepared,result)
    except (ValueError,TypeError,OverflowError) as exc:
        st.info(f'Error analysis unavailable: {exc}')
        return
    st.caption(f'Uses stored test predictions; no new predictions are generated for this section. '
               f'{analysis["omitted"]:,} invalid rows omitted from these diagnostics only. Evaluation metrics are unchanged.')
    for sentence in analysis['observations']:
        st.text(sentence)
    if run.config.problem=='classification':
        st.subheader('Actual and predicted classes',anchor=False)
        st.dataframe(analysis['breakdown'],hide_index=True,width='stretch',height=300)
        st.subheader('Per-class evaluation',anchor=False)
        st.dataframe(analysis['per_class'],hide_index=True,width='stretch',height=300)
        st.caption('Precision, recall, F1 and support are read from the stored classification report; undefined scores were set to zero by the engine.')
        if analysis['binary'] is not None:
            st.write(analysis['binary'])
            st.caption('False positive: negative actual label predicted positive. False negative: positive actual label predicted negative.')
        else:
            st.caption('Multiclass errors are shown as actual-to-predicted class pairs; no binary positive class is imposed.')
        st.subheader('Misclassified examples',anchor=False)
    else:
        st.subheader('Residual summary',anchor=False)
        st.dataframe(pd.DataFrame([analysis['summary']]),hide_index=True,width='stretch')
        st.caption('Residual = actual − predicted. Positive residuals indicate underprediction. '
                   'Counts, signed mean and quantiles describe this test sample; they do not establish causal effects or fairness bias.')
        if not analysis['ranges'].empty:
            st.subheader('Errors by observed target range',anchor=False)
            st.dataframe(analysis['ranges'],hide_index=True,width='stretch')
            st.caption('Up to four quantile ranges, with duplicates merged. Requires at least 20 finite rows and four distinct targets. '
                       'Ranges with fewer than five observations are excluded from comparative observations. '
                       'Differences can suggest a pattern to investigate, not proof of systematic bias.')
        else:
            st.caption(analysis.get('ranges_reason') or 'Not enough target variation or observations for meaningful target-range analysis.')
        st.subheader('Largest absolute errors',anchor=False)
    samples=analysis['samples'].head(100).copy()
    if samples.empty:
        st.info('No eligible prediction errors to inspect.')
    else:
        reveal=st.multiselect('Optional input columns to inspect',list(run.config.features),default=[],max_selections=10,
                              key=f'insights_reveal_{active.fingerprint}_{name}')
        for column in reveal:
            samples[f'Input: {column}']=active.frame.iloc[samples['Row position'].to_numpy()][column].to_numpy()
        st.dataframe(samples,hide_index=True,width='stretch',height=350)
        st.caption('At most 100 examples. Only row positions and outcomes are shown by default; selected inputs are revealed explicitly.')
    st.caption('These explanations describe one fitted model and one holdout split. Feature influence is not causation, '
               'and residual patterns alone do not prove model bias. Reusing this holdout to change features or choose models '
               'can bias subsequent evaluation; independent validation is still needed.')
